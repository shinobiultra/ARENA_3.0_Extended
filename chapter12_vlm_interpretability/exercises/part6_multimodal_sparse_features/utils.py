"""Loading, hooking and plotting helpers for [12.6] Multimodal SAEs, Transcoders and Crosscoders.

Nothing in here is part of the method you're learning. It downloads COCO photos and the pinned LLaVA-OneVision
checkpoint, runs the model while recording the activations the notebook asks for, applies the residual-stream edits
you write, and draws pictures. The sparse models, the cross-modal scores, the attribution and the ablations are all
in the notebook.
"""

import collections
import gc
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from PIL import Image, ImageDraw

SECTION_DIR = Path(__file__).parent
DATA_DIR = SECTION_DIR.parent / "data"  # shared by the chapter's lessons (not committed)


def _data_dir(*parts: str) -> Path:
    """A folder inside DATA_DIR, which keeps itself out of git."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitignore").write_text("*\n")
    folder = DATA_DIR.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def free_memory() -> None:
    """Collect garbage and empty the CUDA cache (call after `del adapter`)."""
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------------------------
# The warm-up organism (Part 1): a hand-specified four-patch route, kept from the earlier version of this lesson
# ---------------------------------------------------------------------------------------------------------------------


    return t.cat(outs) if isinstance(outs[0], t.Tensor) else [x for o in outs for x in o]


# ---------------------------------------------------------------------------------------------------------------------
# COCO photos with object masks (Part 4 and the quiz)
# ---------------------------------------------------------------------------------------------------------------------

# The same annotations, image server and selection rule as [12.2], so the chapter's 1,000 photos are downloaded once.
COCO_ANNOTATIONS = {
    "repo_id": "pcuenq/coco2017-instances",
    "filename": "instances_val2017.json",
    "revision": "0d2b1478a7c692d6227612841b28512da3def874",
}
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"

# One word per COCO class for the lenses to look for (the class name itself where it's one word).
LENS_WORDS = {
    "traffic light": "traffic", "fire hydrant": "hydrant", "stop sign": "stop", "parking meter": "meter",
    "sports ball": "ball", "baseball bat": "bat", "baseball glove": "glove", "tennis racket": "racket",
    "wine glass": "glass", "hot dog": "hotdog", "potted plant": "plant", "dining table": "table",
    "cell phone": "phone", "teddy bear": "teddy", "hair drier": "dryer",
}


@dataclass
class CocoPhoto:
    """A square photo and its objects: COCO class names and per-object boolean masks at the photo's size."""

    image: Image.Image
    image_id: int
    labels: list[str]
    masks: np.ndarray  # (n_objects, size, size) bool

    @property
    def main(self) -> str:
        """The class of the largest object."""
        return self.labels[int(self.masks.sum((1, 2)).argmax())]


def _coco_annotations() -> dict:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo_type="dataset", **COCO_ANNOTATIONS)).read_text())


def coco_class_names() -> list[str]:
    """COCO's 80 class names, in category-id order."""
    return [c["name"] for c in sorted(_coco_annotations()["categories"], key=lambda c: c["id"])]


def show_photos(photos: list["CocoPhoto"], ncols: int = 6):
    """Photos with their main object's mask outlined and their labels as titles."""
    fig, axes = plt.subplots(1, len(photos), figsize=(2.6 * len(photos), 3.0))
    for ax, p in zip(np.atleast_1d(axes), photos):
        ax.imshow(p.image)
        main = int(p.masks.sum((1, 2)).argmax())
        ax.contour(p.masks[main], levels=[0.5], colors="yellow", linewidths=1.2)
        ax.set_title(f"main: {p.main}\n" + ", ".join(sorted(set(p.labels)))[:40], fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def _download(file_names: list[str], folder: Path) -> list[Path]:
    def fetch(name: str) -> Path:
        path = folder / name
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                urllib.request.urlretrieve(COCO_IMAGE_URL.format(name), partial)
                partial.rename(path)
            except OSError:
                time.sleep(2**attempt)
        if not path.exists():
            raise RuntimeError(f"Could not download {name}")
        return path

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(fetch, file_names))


def _square_masks(anns: list[dict], info: dict, size: int) -> np.ndarray:
    """Rasterise polygon masks, then take the same centre square and resize as the photo."""
    w, h = info["width"], info["height"]
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    masks = []
    for a in anns:
        m = Image.new("L", (w, h), 0)
        for poly in a["segmentation"]:
            if len(poly) >= 6:
                ImageDraw.Draw(m).polygon(list(map(float, poly)), fill=255)
        masks.append(np.array(m.crop((left, top, left + s, top + s)).resize((size, size), Image.NEAREST)) > 127)
    return np.stack(masks) if masks else np.zeros((0, size, size), bool)


def _centre_square(image: Image.Image, size: int) -> Image.Image:
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return image.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def _photos(image_ids: list[int], data: dict, size: int, min_area: float) -> list[CocoPhoto]:
    categories = {c["id"]: c["name"] for c in data["categories"]}
    infos = {im["id"]: im for im in data["images"]}
    by_image = collections.defaultdict(list)
    for ann in data["annotations"]:
        if not ann["iscrowd"]:
            by_image[ann["image_id"]].append(ann)
    paths = _download([infos[i]["file_name"] for i in image_ids], _data_dir("coco_val2017"))
    photos = []
    for image_id, path in zip(image_ids, paths):
        info = infos[image_id]
        masks = _square_masks(by_image[image_id], info, size)
        keep = masks.mean((1, 2)) >= min_area
        labels = [categories[a["category_id"]] for a, k in zip(by_image[image_id], keep) if k]
        photos.append(CocoPhoto(_centre_square(Image.open(path).convert("RGB"), size), image_id, labels, masks[keep]))
    return photos


def load_coco_photos(n: int = 200, size: int = 448, seed: int = 0) -> list[CocoPhoto]:
    """
    `n` photos from the chapter's 1,000-photo COCO subset (the [12.2] rule: one object covers at least 10% of the
    photo, no object of another class covers more than 5%, at most 40 per class), chosen at random with `seed`. Each
    keeps every object that covers at least 0.5% of its centre square, with its mask.
    """
    data = _coco_annotations()
    categories = {c["id"]: c["name"] for c in data["categories"]}
    infos = {im["id"]: im for im in data["images"]}
    by_image = collections.defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)
    rows, per_class = [], collections.Counter()
    for image_id in sorted(by_image):
        anns, info = by_image[image_id], infos[image_id]
        area = info["width"] * info["height"]
        biggest = max(anns, key=lambda a: a["area"])
        if biggest["iscrowd"]:
            continue
        other = max([a["area"] for a in anns if a["category_id"] != biggest["category_id"]] or [0]) / area
        name = categories[biggest["category_id"]]
        if biggest["area"] / area >= 0.1 and other < 0.05 and per_class[name] < 40:
            per_class[name] += 1
            rows.append(image_id)
    rows = rows[:1000]
    chosen = sorted(np.random.default_rng(seed).choice(rows, size=n, replace=False).tolist())
    return _photos(chosen, data, size, min_area=0.005)




def cell_coverage(mask: np.ndarray, rows: int = 27, cols: int = 27) -> np.ndarray:
    """(rows, cols): the fraction of each grid cell covered by a (size, size) boolean mask."""
    size = mask.shape[0]
    ys = (np.arange(rows + 1) * size / rows).round().astype(int)
    xs = (np.arange(cols + 1) * size / cols).round().astype(int)
    return np.array([[mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() for c in range(cols)] for r in range(rows)])


# ---------------------------------------------------------------------------------------------------------------------
# The model: LLaVA-OneVision-0.5B, with the recordings and edits the lesson needs
# ---------------------------------------------------------------------------------------------------------------------

LLAVA = {"repo": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "revision": "74dd0bf867a4cda7950c17663794267c60cf4b40", "size": 384}
GRID = 27  # the whole-image view is a 27 x 27 grid of image tokens (729); a second, cropped view follows it
BASE_TOKENS = GRID * GRID


class VLM:
    """
    LLaVA-OneVision-0.5B at a pinned revision: a SigLIP vision tower, a projector and a 24-layer Qwen2 language model
    (d_model = 896). Photos are rendered 384 x 384, so the processor neither resizes nor pads them.

    - `vlm.prepare(images, questions)` builds a batch with the chat template and records `image_pos`, the sequence
      position of every image token (the first 729 are the whole-image grid);
    - `vlm.run(batch, edits={layer: fn}, cache=[layers], grad_layer=layer)` returns the next-token logits, optionally
      applying `fn` to the output residual stream of a layer, caching residual streams, or keeping the gradient.
    """

    def __init__(self, device: str | t.device = "cuda"):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(LLAVA["repo"], revision=LLAVA["revision"])
        self.model = AutoModelForImageTextToText.from_pretrained(
            LLAVA["repo"], revision=LLAVA["revision"], dtype=t.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        self.model.requires_grad_(False)
        self.device = t.device(device)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        language_model = next(m for m in self.model.modules() if hasattr(m, "embed_tokens") and hasattr(m, "layers"))
        self.layers = language_model.layers
        self.n_layers = len(self.layers)
        self.d_model = self.model.config.get_text_config().hidden_size
        self.vision_last = self.model.model.vision_tower.encoder.layers[-1]
        self.image_token_id = self.model.config.image_token_id

    def prepare(self, images: list[Image.Image] | None, questions: list[str]) -> dict:
        content = ([{"type": "image"}] if images is not None else []) + [{"type": "text", "text": ""}]
        texts = []
        for q in questions:
            content[-1]["text"] = q
            texts.append(self.processor.apply_chat_template([{"role": "user", "content": list(content)}], add_generation_prompt=True))
        kwargs = {"images": images} if images is not None else {}
        batch = dict(self.processor(text=texts, return_tensors="pt", padding=True, **kwargs))
        batch = {k: v.to(self.device) if isinstance(v, t.Tensor) else v for k, v in batch.items()}
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.model.dtype)
            is_image = batch["input_ids"] == self.image_token_id
            batch["image_pos"] = is_image.nonzero()[:, 1].view(len(texts), -1)
        return batch

    def run(self, batch: dict, edits: dict | None = None, cache: list[int] | None = None, grad_layer: int | None = None,
            mlp_layer: int | None = None, vision: bool = False, with_grad: bool = False):
        """
        Next-token logits (batch, vocab) in float32. Returns (logits, extras): extras maps `("resid", layer)` to the
        output residual stream of each cached layer, `("mlp_in", layer)` and `("mlp_out", layer)` to the MLP's input
        and output at `mlp_layer`, `"vision"` to the vision tower's last layer, and `"grad"` to d(sum of the margin)
        when `grad_layer` is given (call `extras["backward"](scalar)`).
        """
        extras, handles = {}, []
        edits = edits or {}
        for layer in sorted(set(edits) | set(cache or []) | ({grad_layer} if grad_layer is not None else set())):

            def hook(module, args, output, layer=layer):
                hidden = output[0] if isinstance(output, tuple) else output
                if layer in edits:
                    hidden = edits[layer](hidden)
                if layer == grad_layer:
                    hidden = hidden.detach().requires_grad_(True)
                    extras["grad_hidden"] = hidden
                if cache and layer in cache:
                    extras[("resid", layer)] = hidden.detach()
                return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

            handles.append(self.layers[layer].register_forward_hook(hook))
        if mlp_layer is not None:

            def mlp_hook(module, args, output):
                extras[("mlp_in", mlp_layer)], extras[("mlp_out", mlp_layer)] = args[0].detach(), output.detach()

            handles.append(self.layers[mlp_layer].mlp.register_forward_hook(mlp_hook))
        if vision:
            handles.append(self.vision_last.register_forward_hook(
                lambda module, args, output: extras.__setitem__("vision", (output[0] if isinstance(output, tuple) else output).detach())
            ))
        inputs = {k: v for k, v in batch.items() if k != "image_pos"}
        try:
            with t.set_grad_enabled(with_grad or grad_layer is not None):
                logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        finally:
            for h in handles:
                h.remove()
        return logits, extras

    def free(self):
        del self.model
        free_memory()


@t.no_grad()
def collect_images(vlm: VLM, photos: list[CocoPhoto], layers: list[int], mlp_layer: int, batch_size: int = 8) -> dict:
    """
    Run every photo through the VLM ("Describe the image.") and keep, for its 729 whole-image tokens, the residual stream
    after each of `layers`, the input and output of the MLP at `mlp_layer`, and the vision tower's output (float16, on
    the CPU): {"resid": {layer: (n, 729, 896)}, "mlp_in", "mlp_out": (n, 729, 896), "vision": (n, 729, 1152)}.
    """
    out = {"resid": {l: [] for l in layers}, "mlp_in": [], "mlp_out": [], "vision": []}
    for i in range(0, len(photos), batch_size):
        chunk = photos[i : i + batch_size]
        batch = vlm.prepare([p.image for p in chunk], ["Describe the image."] * len(chunk))
        _, ex = vlm.run(batch, cache=layers, mlp_layer=mlp_layer, vision=True)
        views = ex["vision"].shape[0] // len(chunk)  # the whole-image view is each photo's first
        for b in range(len(chunk)):
            pos = batch["image_pos"][b, :BASE_TOKENS]
            for l in layers:
                out["resid"][l].append(ex[("resid", l)][b, pos].half().cpu())
            out["mlp_in"].append(ex[("mlp_in", mlp_layer)][b, pos].half().cpu())
            out["mlp_out"].append(ex[("mlp_out", mlp_layer)][b, pos].half().cpu())
            out["vision"].append(ex["vision"][b * views].half().cpu())
    return {
        "resid": {l: t.stack(v) for l, v in out["resid"].items()},
        "mlp_in": t.stack(out["mlp_in"]), "mlp_out": t.stack(out["mlp_out"]), "vision": t.stack(out["vision"]),
    }


@t.no_grad()
def collect_text(vlm: VLM, sentences: list[str], layers: list[int], mlp_layer: int, batch_size: int = 32) -> dict:
    """
    Run plain sentences (no chat template, no image) and keep every token's residual stream after each of `layers` and
    the MLP's input and output at `mlp_layer`, without each sentence's first token (a sink, whose norm is far larger
    than any other). Returns {"resid": {layer: (n_tokens, 896)}, "mlp_in", "mlp_out", "sentence": (n_tokens,) the
    index of each token's sentence, "index": (n_tokens,) its position within the sentence}, float16 on the CPU.
    """
    out = {"resid": {l: [] for l in layers}, "mlp_in": [], "mlp_out": [], "sentence": [], "index": []}
    for i in range(0, len(sentences), batch_size):
        chunk = sentences[i : i + batch_size]
        batch = {k: v.to(vlm.device) for k, v in vlm.tokenizer(chunk, return_tensors="pt", padding=True).items()}
        _, ex = vlm.run(batch, cache=layers, mlp_layer=mlp_layer)
        width = batch["input_ids"].shape[1]
        for b in range(len(chunk)):
            real = int(batch["attention_mask"][b].sum())
            keep = slice(width - real + 1, width)
            for l in layers:
                out["resid"][l].append(ex[("resid", l)][b, keep].half().cpu())
            out["mlp_in"].append(ex[("mlp_in", mlp_layer)][b, keep].half().cpu())
            out["mlp_out"].append(ex[("mlp_out", mlp_layer)][b, keep].half().cpu())
            out["sentence"].append(t.full((real - 1,), i + b))
            out["index"].append(t.arange(1, real))
    return {
        "resid": {l: t.cat(v) for l, v in out["resid"].items()},
        "mlp_in": t.cat(out["mlp_in"]), "mlp_out": t.cat(out["mlp_out"]),
        "sentence": t.cat(out["sentence"]), "index": t.cat(out["index"]),
    }


def photo_cover(photos: list[CocoPhoto], class_names: list[str]) -> t.Tensor:
    """(n_photos, n_classes, 729): the largest fraction of an image-token cell that one object of each class covers."""
    cover = np.zeros((len(photos), len(class_names), BASE_TOKENS), np.float32)
    for i, p in enumerate(photos):
        for mask, label in zip(p.masks, p.labels):
            c = class_names.index(label)
            cover[i, c] = np.maximum(cover[i, c], cell_coverage(mask).reshape(-1))
    return t.from_numpy(cover)


def load_tokenizer():
    """LLaVA-OneVision's tokenizer (the Qwen2 one), at the pinned revision, without loading the model."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(LLAVA["repo"], revision=LLAVA["revision"])


def both_view_positions(tokens: t.Tensor, image_pos: t.Tensor) -> t.Tensor:
    """
    Sequence positions of whole-image-grid tokens `tokens` (indices 0..728, row-major in the 27 x 27 grid) in both of the
    model's views of the photo: the whole-image view, and the cropped view that follows it, which has the same grid with
    one extra "newline" token at the end of each row. `image_pos` is the photo's row of `batch["image_pos"]`.
    """
    rows, cols = tokens // GRID, tokens % GRID
    second = BASE_TOKENS + rows * (GRID + 1) + cols
    return t.cat([image_pos[tokens], image_pos[second]])


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

BOTH, IMAGE_ONLY = "#1d3557", "#e76f51"


def plot_signature(views: list[dict], layers: list[int], curve: dict):
    """
    Top: four cross-modal features, each as its best photo with its code laid over the token grid, and its mean activity on
    the held-out word tokens of its six favourite words. Right: cross-modal feature counts by layer, with controls.
    """
    n = len(views)
    fig = plt.figure(figsize=(4.2 * n + 5.5, 7.2))
    grid = fig.add_gridspec(2, n + 2, width_ratios=[1] * n + [1.1, 1.1], height_ratios=[1.2, 1])
    for i, v in enumerate(views):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(v["photo"])
        ax.imshow(v["heat"], extent=(0, v["photo"].size[0], v["photo"].size[1], 0), cmap="magma", alpha=0.6, vmin=0)
        ax.contour(np.kron(v["mask"], np.ones((14, 14))), levels=[0.5], colors="cyan", linewidths=1.0, extent=(0, v["photo"].size[0], v["photo"].size[1], 0), origin="upper")
        ax.set_title(f"feature {v['feature']}, concept '{v['concept']}'\nimage score {v['image_score']:.2f}", fontsize=10)
        ax.axis("off")
        ax = fig.add_subplot(grid[1, i])
        top = np.argsort(-v["per_word"])[:6][::-1]
        colours = ["#c1121f" if v["words"][j] == v["concept"] else "#8d99ae" for j in top]
        ax.barh([v["words"][j] for j in top], v["per_word"][top], color=colours)
        ax.set_title(f"on held-out word tokens (word score {v['word_score']:.2f})", fontsize=9)
        ax.set_xlabel("mean activation")
    ax = fig.add_subplot(grid[:, n:])
    for (kind, name), counts in curve.items():
        colour = BOTH if kind == "both" else IMAGE_ONLY
        label = ("SAE trained on images and words" if kind == "both" else "SAE trained on images only") + (": real pairing" if name == "real" else ": deranged pairing")
        ax.plot(layers, counts, color=colour, lw=2.4 if name == "real" else 1.4, ls="-" if name == "real" else "--", marker="o" if name == "real" else None, label=label)
    ax.set(xlabel="layer", ylabel="features with a cross-modal score of at least 0.3", xticks=layers, title="Cross-modal features by layer", ylim=(0, None))
    ax.legend(fontsize=8)
    fig.suptitle("One feature, two modalities", fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_relative_norms(norms: dict[str, "t.Tensor"]):
    """Histograms of the relative decoder norm of a crosscoder's features (real pairs and deranged pairs)."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1, 51)
    for (name, norm), colour in zip(norms.items(), [BOTH, IMAGE_ONLY]):
        ax.hist(norm.numpy(), bins=bins, alpha=0.6, color=colour, label=name)
    for edge in (0.25, 0.75):
        ax.axvline(edge, color="#6c757d", lw=0.8, ls=":")
    ax.set(xlabel="relative decoder norm  (0 = language model only, 1 = vision tower only)", ylabel="features", title="Which side does each crosscoder feature write to?")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_ablation(results: dict[str, list[float]]):
    """Mean change in the answer margin for each edit, with a 90% band, on one axis."""
    clean = np.array(results["clean"])
    names = list(results)[1:]
    change = [np.array(results[n]) - clean for n in names]
    mean = np.array([c.mean() for c in change])
    band = np.array([1.645 * c.std(ddof=1) / np.sqrt(len(c)) for c in change])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colours = ["#c1121f", "#8d99ae", "#8d99ae", "#8d99ae", "#1d3557"]
    ax.barh(range(len(names)), mean, xerr=band, color=colours, capsize=3)
    ax.set(yticks=range(len(names)), yticklabels=names, xlabel="change in the answer margin (log-odds)", title="Removing features at one layer, against controls")
    ax.axvline(0, color="k", lw=0.8)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()


def show_feature_photos(photos: list[CocoPhoto], maps: "t.Tensor", features: list[int], word_activity: list[float], n_photos: int = 4):
    """One row per feature: its activation on the `n_photos` photos where it fires most, laid over the 27 x 27 token grid."""
    fig, axes = plt.subplots(len(features), n_photos, figsize=(3.0 * n_photos, 3.1 * len(features)), squeeze=False)
    for row, (f, a) in enumerate(zip(features, word_activity)):
        heat = maps[:, :, row]  # (photo, 729)
        for col, i in enumerate(heat.max(1).values.topk(n_photos).indices.tolist()):
            ax = axes[row, col]
            ax.imshow(photos[i].image)
            ax.imshow(heat[i].reshape(GRID, GRID).numpy(), extent=(0, photos[i].image.size[0], photos[i].image.size[1], 0), cmap="magma", alpha=0.6, vmin=0)
            ax.set_title(f"feature {f} (on the word: {a:.1f})\nphoto's main object: {photos[i].main}", fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], edges: dict[str, list[float]], reference: dict[str, list[tuple[str, float]]],
                   ranking: dict[str, float] | None = None, ranking_name: str = "Q3"):
    """One panel per interval question (red dot = this run, grey diamonds = numbers from the lesson), and the
    ranking question's runs as bars."""
    names = list(values) + ([ranking_name] if ranking else [])
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.0), constrained_layout=True)
    for ax, name in zip(axes, names):
        if name == ranking_name and ranking:
            ax.bar(list(ranking), list(ranking.values()), color="#c1121f")
            for i, v in enumerate(ranking.values()):
                ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
            ax.set(title=f"{name}: ranking", ylim=(0, max(ranking.values()) * 1.3 + 0.02))
            continue
        value, cut = values[name], edges[name]
        refs = [v for _, v in reference.get(name, [])]
        left = min(0, value, *refs)
        right = max(cut[-1] * 1.4, value * 1.1, *[v * 1.1 for v in refs])
        bounds = [left, *cut, right]
        for edge in cut:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in reference.get(name, []):
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        letter = "abcde"[sum(value >= e for e in cut)]
        ax.set(title=f"{name}: {value:.3f} ({letter})", xlim=(left, right), ylim=(0, 1), yticks=[])
    plt.show()
