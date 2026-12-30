"""Loading, hooking, scene and plotting helpers for [12.4] Visual Token Flow in Real VLMs.

Nothing in here is part of the method you're learning. It renders the coloured-shape scenes, downloads COCO photos and
pinned checkpoints, runs a VLM with the edits you write (attention edits, residual-stream edits and caches), and draws
pictures. Finding the decoder, the image tokens, the knockout, the patching and the lenses all live in the notebook.
"""

import collections
import gc
import http.client
import itertools
import json
import random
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


def render_grid(target_patch: int = 0, colour: int = 0, distractor_patch: int = 3) -> t.Tensor:
    """A (32, 32, 3) image with a red (colour=0) or blue (colour=1) target patch and an opposite-colour distractor."""
    image = t.full((32, 32, 3), 0.04, dtype=t.float64)
    for patch, c in [(target_patch, colour), (distractor_patch, 1 - colour)]:
        row, col = divmod(patch, 2)
        image[row * 16 + 2 : row * 16 + 14, col * 16 + 2 : col * 16 + 14] = t.tensor([0.9, 0.05, 0.05] if c == 0 else [0.05, 0.05, 0.9])
    return image


def grid_features(images: t.Tensor, grid: int = 2) -> t.Tensor:
    """(batch, H, W, 3) images -> (batch, grid*grid, 2): mean red and blue channel per patch, row-major."""
    batch, height, width, _ = images.shape
    patches = images.reshape(batch, grid, height // grid, grid, width // grid, 3).permute(0, 1, 3, 2, 4, 5)
    return patches.mean(dim=(3, 4))[..., [0, 2]].reshape(batch, grid * grid, 2)


def flow_step(h: t.Tensor, layer: int) -> t.Tensor:
    """
    One transition of the organism's three-transition route, on residuals (batch, 6, 6): positions 0-3 are image
    patches, 4 the question, 5 the answer; coordinates 0-1 are red/blue content, 2-5 a one-hot spatial code.

    Transition 0: the question attends over the four patches with its spatial code and copies their colour.
    Transition 1: the answer copies the question's colour. Transition 2: identity.
    """
    out = h.clone()
    if layer == 0:
        scores = t.einsum("bd,bkd->bk", h[:, 4, 2:] * 16, h[:, :4, 2:]) / 2.0
        out[:, 4, :2] += t.einsum("bk,bkc->bc", scores.softmax(-1), h[:, :4, :2])
    elif layer == 1:
        out[:, 5, :2] += h[:, 4, :2]
    elif layer != 2:
        raise ValueError("The organism has transitions 0, 1, 2")
    return out


def run_flow(initial: t.Tensor) -> dict[int, t.Tensor]:
    """Residuals at boundaries 0 (input) to 3 (output)."""
    cache = {0: initial.clone()}
    for layer in range(3):
        cache[layer + 1] = flow_step(cache[layer], layer)
    return cache


# ---------------------------------------------------------------------------------------------------------------------
# Coloured-shape scenes (Parts 2 and 3)
# ---------------------------------------------------------------------------------------------------------------------

SCENE_COLOURS = {"red": (215, 35, 35), "green": (35, 160, 50), "blue": (35, 70, 215), "yellow": (235, 205, 25)}
QUADRANTS = {"top left": (0, 0), "top right": (1, 0), "bottom left": (0, 1), "bottom right": (1, 1)}
BACKGROUND = (235, 235, 235)


@dataclass(frozen=True)
class Shape:
    quadrant: str
    colour: str
    kind: str  # "circle" or "square"

    def box(self, size: int, radius: float = 0.15) -> tuple[float, float, float, float]:
        """The shape's bounding box (x0, y0, x1, y1) in pixels, for an image of side `size`."""
        qx, qy = QUADRANTS[self.quadrant]
        cx, cy, r = (qx + 0.5) * size / 2, (qy + 0.5) * size / 2, radius * size
        return (cx - r, cy - r, cx + r, cy + r)


def render_scene(shapes: list[Shape], size: int) -> Image.Image:
    """A light-grey square image of side `size` with each shape drawn in its quadrant."""
    image = Image.new("RGB", (size, size), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for shape in shapes:
        (draw.ellipse if shape.kind == "circle" else draw.rectangle)(shape.box(size), fill=SCENE_COLOURS[shape.colour])
    return image


def shape_mask(shape: Shape, size: int) -> np.ndarray:
    """(size, size) boolean mask of the pixels a shape covers."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    (draw.ellipse if shape.kind == "circle" else draw.rectangle)(shape.box(size), fill=255)
    return np.array(mask) > 127


def shape_box_mask(shape: Shape, size: int) -> np.ndarray:
    """(size, size) boolean mask of a shape's bounding box (for choosing background cells well clear of it)."""
    return shape_mask(Shape(shape.quadrant, shape.colour, "square"), size)


@dataclass
class ScenePair:
    """A target shape, a distractor, the question about the target, and the counterfactual with the target recoloured."""

    target: Shape
    distractor: Shape
    new_colour: str  # the target's colour in the counterfactual (different from both shapes' colours)

    @property
    def shapes(self) -> list[Shape]:
        return [self.target, self.distractor]

    @property
    def counterfactual(self) -> list[Shape]:
        return [Shape(self.target.quadrant, self.new_colour, self.target.kind), self.distractor]


def make_scene_pairs(n: int, seed: int = 0) -> list[ScenePair]:
    """`n` scene pairs: every (target quadrant, distractor quadrant, colours) combination, shuffled with `seed`."""
    rng = random.Random(seed)
    combos = [
        (q1, q2, c1, c2, c3)
        for q1, q2 in itertools.permutations(QUADRANTS, 2)
        for c1, c2, c3 in itertools.permutations(SCENE_COLOURS, 3)
    ]
    rng.shuffle(combos)
    return [
        ScenePair(Shape(q1, c1, rng.choice(["circle", "square"])), Shape(q2, c2, rng.choice(["circle", "square"])), c3)
        for q1, q2, c1, c2, c3 in combos[:n]
    ]


def make_position_pairs(n: int, seed: int = 0) -> list[tuple[Shape, Shape, Shape]]:
    """
    `n` (target, other shape, moved target) triples for the position question: the other shape sits in the same row as
    the target; the counterfactual moves the target to the other row (top <-> bottom), in the same column.
    """
    names = {(0, 0): "top left", (1, 0): "top right", (0, 1): "bottom left", (1, 1): "bottom right"}
    triples = []
    for col, row, c1, c2, k1, k2 in itertools.product([0, 1], [0, 1], SCENE_COLOURS, SCENE_COLOURS, ["circle", "square"], ["circle", "square"]):
        if c1 != c2:
            triples.append((Shape(names[(col, row)], c1, k1), Shape(names[(1 - col, row)], c2, k2), Shape(names[(col, 1 - row)], c1, k1)))
    random.Random(seed).shuffle(triples)
    return triples[:n]


def position_batches(adapter, triples: list, batch_size: int) -> list[dict]:
    """
    Batches for "Is the <colour> shape at the top or the bottom of the image?", in the format of `scene_batches`: clean
    and counterfactual inputs, `sets` (image, question, last), the two answers' ids as `colour_ids` (so that
    `colour_accuracy` works unchanged), and `descriptions`, the same scene described in words, for a text-only run.
    """
    size = adapter.family.image_size
    ids = adapter.word_ids(["Top", "Bottom"])
    side = lambda shape: ids[0] if "top" in shape.quadrant else ids[1]
    batches = []
    for i in range(0, len(triples), batch_size):
        chunk = triples[i : i + batch_size]
        questions = [f"Is the {target.colour} shape at the top or the bottom of the image? Answer with one word." for target, _, _ in chunk]
        clean = adapter.prepare([render_scene([target, other], size) for target, other, _ in chunk], questions)
        corrupt = adapter.prepare([render_scene([moved, other], size) for _, other, moved in chunk], questions)
        seq = clean["input_ids"].shape[1]
        text = t.arange(int(clean["image_pos"][0, -1]) + 1, seq, device=adapter.device).expand(len(chunk), -1)
        batches.append(dict(
            clean=clean, corrupt=corrupt, questions=questions,
            sets={"image": clean["image_pos"], "question": text[:, :-1], "last": text[:, -1:]},
            text=text,
            colour_ids=t.tensor(ids, device=adapter.device),
            clean_ids=t.tensor([side(target) for target, _, _ in chunk], device=adapter.device),
            corrupt_ids=t.tensor([side(moved) for _, _, moved in chunk], device=adapter.device),
            descriptions=[
                f"In the image, there is a {target.colour} {target.kind} in the {target.quadrant} and a {other.colour} "
                f"{other.kind} in the {other.quadrant}. {q}" for (target, other, _), q in zip(chunk, questions)
            ],
        ))
    return batches


# ---------------------------------------------------------------------------------------------------------------------
# Families: where each checkpoint lives and how its processor lays out an image
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    """A VLM checkpoint at a pinned revision, and the size we render images at for it."""

    key: str
    repo: str
    revision: str
    image_size: int  # we render square images at this size, so the processor doesn't resize them
    gated: bool = False


FAMILIES = {
    "qwen": Family("qwen", "Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3", 336),
    "llava": Family("llava", "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "74dd0bf867a4cda7950c17663794267c60cf4b40", 384),
    "paligemma": Family("paligemma", "google/paligemma2-3b-mix-224", "8e40ab4cc5df93dfb7fd2fff754bcdff8b62ee78", 224, gated=True),
    "molmo": Family("molmo", "allenai/Molmo2-4B", "042abfa7a38879a376cec03d949eff0aefaa0600", 336),
}


@dataclass(frozen=True)
class GridSegment:
    """
    One rectangular grid of image tokens inside a sequence's image-token span. Cell (row, col) of the grid is image
    token number `offset + row * row_stride + col` within the span (counting only image tokens). A `row_stride`
    larger than `cols` means each row is followed by extra tokens, such as LLaVA-OneVision's "newline" token.
    """

    offset: int
    rows: int
    cols: int
    row_stride: int


def image_layout(family: str, processor, batch: dict) -> list[GridSegment]:
    """How the processor laid one square image out as image tokens (the same for every image in a batch)."""
    if family == "qwen":
        _, h, w = batch["image_grid_thw"][0].tolist()
        merge = processor.image_processor.merge_size
        return [GridSegment(0, h // merge, w // merge, w // merge)]
    if family == "llava":
        # the whole image resized to 384 (27 x 27), then the any-resolution crops, each row followed by a newline token
        from transformers.image_processing_utils import select_best_resolution

        base = int(round(processor.num_image_tokens**0.5))  # 27 x 27 for the whole image
        h, w = batch["image_sizes"][0].tolist()
        ph, pw = batch["pixel_values"].shape[-2:]
        bh, bw = select_best_resolution([h, w], processor.image_processor.image_grid_pinpoints)
        unpadded, rows = processor._get_unpadded_features(h, w, base, base, bh // ph, bw // pw)
        cols = unpadded // rows
        return [GridSegment(0, base, base, base), GridSegment(base * base, rows, cols, cols + 1)]
    if family == "paligemma":
        side = int(round(processor.image_seq_length**0.5))
        return [GridSegment(0, side, side, side)]
    # Molmo 2 lays out a low-resolution view and several overlapping crops; the zoo cell only blocks all image tokens,
    # so it doesn't need the grid (mapping an object to Molmo's crops is left as an exercise for the curious).
    return []


# ---------------------------------------------------------------------------------------------------------------------
# Attention edits: one wrapper around the SDPA kernel, active only for the attention modules we register
# ---------------------------------------------------------------------------------------------------------------------

_ACTIVE_EDITS: dict[int, Callable] = {}
_ORIGINAL_SDPA = None


def _repeat_kv(x: t.Tensor, n: int) -> t.Tensor:
    return x if n == 1 else x.repeat_interleave(n, dim=1)


def _edited_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    edit = _ACTIVE_EDITS.get(id(module))
    if edit is None and kwargs.get("softcap") is None:
        return _ORIGINAL_SDPA(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
    edit = edit or (lambda probs: probs)  # Gemma 2's soft-capped scores need this path even without an edit
    n_rep = query.shape[1] // key.shape[1]
    key, value = _repeat_kv(key, n_rep), _repeat_kv(value, n_rep)
    scaling = scaling if scaling is not None else query.shape[-1] ** -0.5
    scores = (query.float() @ key.float().transpose(-1, -2)) * scaling
    if kwargs.get("softcap") is not None:
        scores = kwargs["softcap"] * t.tanh(scores / kwargs["softcap"])
    q_len, k_len = scores.shape[-2:]
    if attention_mask is None:
        causal = t.ones(q_len, k_len, dtype=t.bool, device=scores.device).tril(k_len - q_len)
        scores = scores.masked_fill(~causal, float("-inf"))
    elif attention_mask.dtype == t.bool:
        scores = scores.masked_fill(~attention_mask[..., :k_len], float("-inf"))
    else:
        scores = scores + attention_mask[..., :k_len].float()
    probs = scores.softmax(dim=-1)
    probs = edit(probs)  # your edit: (batch, heads, queries, keys) -> same shape
    out = probs.to(value.dtype) @ value
    return out.transpose(1, 2).contiguous(), None


def _install_attention_wrapper():
    global _ORIGINAL_SDPA
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    if _ORIGINAL_SDPA is None:
        _ORIGINAL_SDPA = AttentionInterface._global_mapping["sdpa"]
        AttentionInterface.register("sdpa", _edited_attention)
        # Gemma 2 (PaliGemma 2) refuses "sdpa" because of its soft-capped scores, so it gets the same wrapper under its
        # own name, with eager-style (additive float) masks.
        AttentionInterface.register("vlm_edit", _edited_attention)
        AttentionMaskInterface.register("vlm_edit", eager_mask)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is _edited_attention


def _attention_module(layer: t.nn.Module) -> t.nn.Module:
    for name in ["self_attn", "attn", "self_attention"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"no attention module found in {type(layer).__name__}")


# ---------------------------------------------------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------------------------------------------------


class VLMAdapter:
    """
    One interface to four VLM families. `find_decoder` is your function from Part 1: it returns the language model's
    decoder layers, its final norm and its LM head.

    - `adapter.prepare(images, questions)` builds a batch (chat template, processor) and records the image-token
      positions and grid layout;
    - `adapter.run(batch, attn_edits=..., resid_edits=..., cache=...)` runs it and returns the next-token logits;
    - `adapter.unembed(hidden, ids)` applies the final norm and the LM head (restricted to `ids`) to residual states.
    """

    def __init__(self, family: str, find_decoder: Callable, device: str | t.device = "cuda", dtype=t.bfloat16):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        _install_attention_wrapper()
        self.family = FAMILIES[family]
        f = self.family
        self.processor = AutoProcessor.from_pretrained(f.repo, revision=f.revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            f.repo, revision=f.revision, dtype=dtype, attn_implementation="vlm_edit" if family == "paligemma" else "sdpa"
        ).to(device).eval()
        self.device = t.device(device)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.layers, self.norm, self.lm_head = find_decoder(self.model)
        self.n_layers = len(self.layers)
        text_config = self.model.config.get_text_config()
        self.n_heads = text_config.num_attention_heads
        self.d_model = text_config.hidden_size
        config = self.model.config
        self.image_token_id = getattr(config, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = getattr(config, "image_token_index")

    # ----- inputs -----

    def chat(self, question: str, with_image: bool = True) -> str:
        if self.family.key == "paligemma":
            return ("<image>" if with_image else "") + "answer en " + question
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": question}]
        return self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)

    def prepare(self, images: list[Image.Image] | None, questions: list[str]) -> dict:
        """A batch dict of processor tensors on the device, plus `image_pos` (batch, n_image_tokens) and `layout`."""
        texts = [self.chat(q, with_image=images is not None) for q in questions]
        kwargs = {"images": images} if images is not None else {}
        batch = dict(self.processor(text=texts, return_tensors="pt", padding=True, **kwargs))
        batch.pop("labels", None)  # PaliGemma's processor adds training labels
        batch = {k: v.to(self.device) if isinstance(v, t.Tensor) else v for k, v in batch.items()}
        if "pixel_values" in batch and batch["pixel_values"].is_floating_point():
            batch["pixel_values"] = batch["pixel_values"].to(self.model.dtype)
        if images is not None:
            is_image = batch["input_ids"] == self.image_token_id
            counts = is_image.sum(-1)
            assert (counts == counts[0]).all(), "every image in a batch must give the same number of image tokens"
            batch["image_pos"] = is_image.nonzero()[:, 1].view(len(texts), -1)
            batch["n_image_tokens"] = int(counts[0])
            batch["layout"] = image_layout(self.family.key, self.processor, batch)
        return batch

    def prepare_text(self, texts: list[str]) -> dict:
        """Plain text, no chat template and no image (for phrase banks and Patchscope target prompts)."""
        batch = dict(self.tokenizer(texts, return_tensors="pt", padding=True))
        return {k: v.to(self.device) for k, v in batch.items()}

    # ----- running -----

    @contextmanager
    def edits(self, attn_edits: dict | None = None, resid_edits: dict | None = None, cache: list[int] | None = None):
        """
        attn_edits: {layer: fn(probs) -> probs}, applied to the softmaxed attention pattern (batch, heads, q, k).
        resid_edits: {layer: fn(resid) -> resid}, applied to the layer's output residual stream (batch, seq, d_model).
        cache: layers whose output residual stream to store; yields the dict it fills.
        """
        stored, handles = {}, []
        try:
            for layer, fn in (attn_edits or {}).items():
                _ACTIVE_EDITS[id(_attention_module(self.layers[layer]))] = fn
            for layer in sorted(set(resid_edits or {}) | set(cache or [])):

                def hook(module, args, output, layer=layer):
                    hidden = output[0] if isinstance(output, tuple) else output
                    if resid_edits and layer in resid_edits:
                        hidden = resid_edits[layer](hidden)
                    if cache and layer in cache:
                        stored[layer] = hidden.detach()
                    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

                handles.append(self.layers[layer].register_forward_hook(hook))
            yield stored
        finally:
            for h in handles:
                h.remove()
            for layer in attn_edits or {}:
                _ACTIVE_EDITS.pop(id(_attention_module(self.layers[layer])), None)

    @t.inference_mode()
    def run(self, batch: dict, attn_edits=None, resid_edits=None, cache=None, return_cache: bool = False):
        """Next-token logits (batch, vocab) in float32, after the given edits. With return_cache, also the cache."""
        model_inputs = {k: v for k, v in batch.items() if k not in ("image_pos", "n_image_tokens", "layout")}
        with self.edits(attn_edits, resid_edits, cache) as stored:
            logits = self.model(**model_inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        return (logits, stored) if return_cache else logits

    def unembed(self, hidden: t.Tensor, ids: list[int] | t.Tensor | None = None) -> t.Tensor:
        """Final norm then LM head: (..., d_model) -> logits (..., vocab), or only the columns `ids`; float32."""
        with t.inference_mode():
            normed = self.norm(hidden.to(self.lm_head.weight.dtype))
            if ids is None:
                return self.lm_head(normed).float()
            return (normed @ self.lm_head.weight[t.as_tensor(ids, device=normed.device)].T).float()

    def word_ids(self, words: list[str]) -> list[int]:
        """The first token of each word (as the model would write it), checking they are all different."""
        ids = [self.tokenizer.encode(w, add_special_tokens=False)[0] for w in words]
        assert len(set(ids)) == len(ids), f"words share a first token: {words}"
        return ids

    def free(self):
        del self.model
        free_memory()


def run_batched(fn: Callable, items: list, batch_size: int) -> list:
    """Call fn on consecutive slices of items and concatenate the results (tensors or lists)."""
    outs = [fn(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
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


DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever


def _download(file_names: list[str], folder: Path) -> list[Path]:
    def fetch(name: str) -> Path:
        path = folder / name
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                partial.write_bytes(urllib.request.urlopen(COCO_IMAGE_URL.format(name), timeout=DOWNLOAD_TIMEOUT).read())
                partial.rename(path)
            except (OSError, http.client.HTTPException):  # no answer, or broken off halfway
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


def load_two_object_photos(n: int = 40, size: int = 448, seed: int = 0) -> list[CocoPhoto]:
    """
    `n` COCO val2017 photos with exactly two large objects of different classes (each covering 8-40% of the photo)
    and nothing else above 1%. val2017 has only 117 such photos, so for n <= 39 `seed` picks a random 3n of them; for
    n = 40 it takes them all, and returns the first 40 (by image id) that keep exactly two objects. A few MB.
    """
    data = _coco_annotations()
    infos = {im["id"]: im for im in data["images"]}
    by_image = collections.defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)
    candidates = []
    for image_id in sorted(by_image):
        info, anns = infos[image_id], by_image[image_id]
        if any(a["iscrowd"] for a in anns):
            continue
        s2 = min(info["width"], info["height"]) ** 2
        fracs = sorted(((a["area"] / s2, a["category_id"]) for a in anns), reverse=True)
        if len(fracs) >= 2 and all(0.08 <= f <= 0.4 for f, _ in fracs[:2]) and fracs[0][1] != fracs[1][1] \
                and all(f < 0.01 for f, _ in fracs[2:]):
            candidates.append(image_id)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(candidates, size=min(3 * n, len(candidates)), replace=False).tolist())
    photos = [p for p in _photos(chosen, data, size, min_area=0.03) if len(p.labels) == 2 and len(set(p.labels)) == 2]
    return photos[:n]


def remove_object(photo: CocoPhoto, which: int = 0) -> Image.Image:
    """The photo with one object's pixels painted over in the mean colour of the pixels outside it."""
    pixels = np.array(photo.image).copy()
    mask = photo.masks[which]
    pixels[mask] = pixels[~mask].mean(0).astype(np.uint8)
    return Image.fromarray(pixels)


def two_object_batches(adapter, photos: list[CocoPhoto], mask_to_positions: Callable, batch_size: int = 8) -> list[dict]:
    """
    Batches asking "Is there a <first object> in the image?", clean = the photo, counterfactual = the photo with that
    object painted over, in the format of `scene_batches`. The "object" set is padded per row by repeating a position
    (copying a position twice changes nothing).
    """
    ids = adapter.word_ids(["Yes", "No"])
    batches = []
    for i in range(0, len(photos), batch_size):
        chunk = photos[i : i + batch_size]
        questions = [f"Is there a {p.labels[0]} in the image? Answer yes or no." for p in chunk]
        clean = adapter.prepare([p.image for p in chunk], questions)
        corrupt = adapter.prepare([remove_object(p) for p in chunk], questions)
        cells = [mask_to_positions(p.masks[0], clean["layout"]) for p in chunk]
        width = max(map(len, cells))
        padded = t.tensor([c + [c[0]] * (width - len(c)) for c in cells], device=adapter.device)
        rows = t.arange(len(chunk), device=adapter.device)[:, None]
        batches.append(dict(
            clean=clean, corrupt=corrupt, questions=questions,
            sets={"image": clean["image_pos"], "object": clean["image_pos"][rows, padded]},
            clean_ids=t.full((len(chunk),), ids[0], device=adapter.device),
            corrupt_ids=t.full((len(chunk),), ids[1], device=adapter.device),
            object_cells=[len(c) for c in cells],
        ))
    return batches


def cell_coverage(mask: np.ndarray, segment: GridSegment) -> np.ndarray:
    """(rows, cols): the fraction of each grid cell covered by a (size, size) boolean mask."""
    size = mask.shape[0]
    ys = (np.arange(segment.rows + 1) * size / segment.rows).round().astype(int)
    xs = (np.arange(segment.cols + 1) * size / segment.cols).round().astype(int)
    return np.array([[mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() for c in range(segment.cols)] for r in range(segment.rows)])


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

STYLE = {
    "knockout": dict(color="#1d3557", lw=2.4),
    "image": dict(color="#e63946", lw=2.0),
    "object": dict(color="#f4a261", lw=2.0),
    "question": dict(color="#2a9d8f", lw=2.0),
    "last": dict(color="#6a4c93", lw=2.0),
    "full": dict(color="#adb5bd", lw=1.2, ls=":"),
    "background knockout": dict(color="#1d3557", lw=1.2, ls="--"),
    "object knockout": dict(color="#f4a261", lw=1.6, ls="-"),
    "background": dict(color="#e63946", lw=1.2, ls="--"),
    "text-only": dict(color="#6c757d", lw=1.0, ls="-."),
    "shuffled image": dict(color="#6c757d", lw=1.0, ls=":"),
}


def plot_toy_sweep(images: t.Tensor, curves: dict[str, list[float]]):
    """The organism's two images and its recovery heatmap (position set x boundary)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1, 3]})
    for ax, image, title in zip(axes[:2], images, ["clean: red target", "corrupted: blue target"]):
        ax.imshow(image.numpy())
        ax.set_title(title)
        ax.axis("off")
    values = np.array(list(curves.values()))
    im = axes[2].imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axes[2].set(xticks=range(4), yticks=range(len(curves)), yticklabels=list(curves), xlabel="boundary patched",
                title="Recovery of the answer's red-vs-blue margin")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            axes[2].text(c, r, f"{values[r, c]:.2f}", ha="center", va="center", color="white" if values[r, c] < 0.5 else "black")
    fig.colorbar(im, ax=axes[2])
    plt.tight_layout()
    plt.show()


def show_scene_pairs(pairs: list["ScenePair"], size: int):
    """Each pair's clean scene above its counterfactual, with the target's quadrant and colours as titles."""
    fig, axes = plt.subplots(2, len(pairs), figsize=(2.6 * len(pairs), 5.6))
    for j, pair in enumerate(pairs):
        for i, (shapes, label) in enumerate([(pair.shapes, pair.target.colour), (pair.counterfactual, pair.new_colour)]):
            axes[i, j].imshow(render_scene(shapes, size))
            axes[i, j].set_title(f"{'clean' if i == 0 else 'counterfactual'}: {pair.target.quadrant} is {label}", fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.show()


def show_token_grid(image: Image.Image, layout: list[GridSegment], positions: list[int], title: str, ax=None):
    """The image with the first grid segment drawn over it and the cells in `positions` (in that segment) shaded."""
    seg = layout[0]
    size = image.size[0]
    ax = ax or plt.gca()
    ax.imshow(image)
    for r in range(seg.rows + 1):
        ax.axhline(r * size / seg.rows - 0.5, color="white", lw=0.4, alpha=0.7)
    for c in range(seg.cols + 1):
        ax.axvline(c * size / seg.cols - 0.5, color="white", lw=0.4, alpha=0.7)
    for p in positions:
        if seg.offset <= p < seg.offset + seg.rows * seg.row_stride:
            r, c = divmod(p - seg.offset, seg.row_stride)
            if c < seg.cols:
                ax.add_patch(plt.Rectangle((c * size / seg.cols, r * size / seg.rows), size / seg.cols, size / seg.rows,
                                           fill=True, color="black", alpha=0.45))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_knockout(curves: dict[str, dict[int, float] | float], title: str, prediction_layer: int | None = None):
    """Accuracy against the first blocked layer, one line per condition (a float draws a horizontal line)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, values in curves.items():
        if isinstance(values, float):
            ax.axhline(values, label=name, **STYLE.get(name, {}))
        else:
            ax.plot(list(values), list(values.values()), label=name, marker="o", ms=3, **STYLE.get(name, {}))
    if prediction_layer is not None:
        ax.axvline(prediction_layer, color="#adb5bd", lw=0.8)
    ax.set(xlabel="first blocked layer L (text positions can't read the blocked tokens in layers L, L+1, ..., last)",
           ylabel="colour accuracy", ylim=(0, 1.05), title=title)
    ax.legend(fontsize=8, loc="center left")
    plt.tight_layout()
    plt.show()


def plot_signature(results: dict[str, dict[str, dict[int, float]]], n_layers: dict[str, int], text_only: dict[str, float]):
    """
    The section's main figure. For each model (solid = first, faded = second), on one relative-depth axis: knockout
    accuracy (image tokens blocked from layer L on), and patching recovery at all image / object / question / last
    positions; background controls dashed, text-only accuracy dash-dotted.
    """
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, (model, curves) in enumerate(results.items()):
        alpha = 1.0 if i == 0 else 0.4
        for name, values in curves.items():
            depth = np.array(list(values)) / (n_layers[model] - 1)
            ax.plot(depth, list(values.values()), alpha=alpha, marker="o", ms=2.5, label=f"{model}: {name}" if i == 0 else None, **STYLE.get(name, {}))
        ax.axhline(text_only[model], alpha=alpha, **STYLE["text-only"], label=f"{model}: text-only accuracy" if i == 0 else None)
    if len(results) > 1:
        ax.plot([], [], color="black", alpha=0.4, label=f"{list(results)[1]} (faded, same colours)")
    ax.set(xlabel="relative depth (layer / last layer)", ylabel="accuracy (knockout) or recovery (patching)",
           ylim=(-0.1, 1.1), title="When does the answer stop needing the image?")
    ax.legend(fontsize=7.5, loc="center left", ncol=1)
    plt.tight_layout()
    plt.show()


def _by_layer(heads: list[tuple[int, int]]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {}
    for layer, head in heads:
        grouped.setdefault(layer, []).append(head)
    return grouped


def steer_edits(heads: list[tuple[int, int]], queries: t.Tensor, keys: t.Tensor, delta: float) -> dict:
    """Attention edits that multiply the chosen heads' attention from `queries` to each row's `keys` by e^delta."""

    def make(hs):
        def edit(probs):
            probs = probs.clone()
            sub = probs[:, hs][:, :, queries]  # (batch, len(hs), n_queries, keys)
            boost = t.ones_like(sub)
            boost.scatter_(-1, keys[:, None, None, :].expand(-1, len(hs), len(queries), -1), float(np.exp(delta)))
            sub = sub * boost
            chosen = probs[:, hs]
            chosen[:, :, queries] = sub / sub.sum(-1, keepdim=True)
            probs[:, hs] = chosen
            return probs

        return edit

    return {layer: make(hs) for layer, hs in _by_layer(heads).items()}


def ablate_edits(heads: list[tuple[int, int]]) -> dict:
    """Attention edits that zero the chosen heads' attention patterns (so their outputs are zero)."""

    def make(hs):
        def edit(probs):
            probs = probs.clone()
            probs[:, hs] = 0
            return probs

        return edit

    return {layer: make(hs) for layer, hs in _by_layer(heads).items()}


def _margin(logits, a, b):
    rows = t.arange(len(logits), device=logits.device)
    return logits[rows, a] - logits[rows, b]


def steering_pull(adapter, batches: list[dict], heads: list[tuple[int, int]], delta: float) -> float:
    """Mean change in (distractor colour - target colour) logit when the heads are steered towards the distractor."""
    pulls = []
    for b in batches:
        base = _margin(adapter.run(b["clean"]), b["distractor_ids"], b["clean_ids"])
        steered = adapter.run(b["clean"], attn_edits=steer_edits(heads, b["text"][0], b["sets"]["distractor"], delta))
        pulls.append(_margin(steered, b["distractor_ids"], b["clean_ids"]) - base)
    return t.cat(pulls).mean().item()


def ablation_accuracy(adapter, batches: list[dict], heads: list[tuple[int, int]]) -> float:
    """Colour accuracy with the heads ablated."""
    correct = []
    for b in batches:
        logits = adapter.run(b["clean"], attn_edits=ablate_edits(heads))
        ids = b["colour_ids"]
        correct.append((ids[logits[:, ids].argmax(-1)] == b["clean_ids"]).float())
    return t.cat(correct).mean().item()


def ablation_effect(adapter, batches: list[dict], heads: list[tuple[int, int]]) -> tuple[float, float]:
    """
    Colour accuracy and the mean margin (logit of the right colour minus the best wrong colour) with the heads ablated.
    Pass `heads=[]` for the unablated model.
    """
    correct, margins = [], []
    for b in batches:
        logits = adapter.run(b["clean"], attn_edits=ablate_edits(heads))[:, b["colour_ids"]].float()
        right = b["colour_ids"][None] == b["clean_ids"][:, None]
        correct.append((logits.argmax(-1) == right.float().argmax(-1)).float())
        margins.append(logits[right] - logits.masked_fill(right, -float("inf")).max(-1).values)
    return t.cat(correct).mean().item(), t.cat(margins).mean().item()


def plot_heads(scores: t.Tensor, top: list[tuple[int, int]], steer_top: float, steer_random: list[float]):
    """Visual-head scores (layer x head) and the steering pull of the top set against layer-matched random sets."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    im = axes[0].imshow(scores.T.cpu().numpy(), aspect="auto", cmap="magma")
    for layer, head in top:
        axes[0].add_patch(plt.Rectangle((layer - 0.5, head - 0.5), 1, 1, fill=False, color="#2a9d8f", lw=1.5))
    axes[0].set(xlabel="layer", ylabel="head", title="Visual-head score: attention from the question to the target (top 10 boxed)")
    fig.colorbar(im, ax=axes[0])
    axes[1].hist(steer_random, bins=12, color="#adb5bd", label="30 layer-matched random sets")
    axes[1].axvline(steer_top, color="#e63946", lw=2.5, label="top 10 visual heads")
    axes[1].set(xlabel="pull towards the distractor's colour (logit)", ylabel="sets", title="Steering")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def show_lens_map(image: Image.Image, segment: GridSegment, top_class: t.Tensor, words: list[str], title: str):
    """The image beside a grid of each image token's top candidate word (the 8 most frequent words coloured)."""
    grid = top_class[: segment.rows * segment.row_stride].view(segment.rows, segment.row_stride)[:, : segment.cols]
    common = [c for c, _ in collections.Counter(grid.flatten().tolist()).most_common(8)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    axes[0].imshow(image)
    axes[0].axis("off")
    colours = plt.get_cmap("tab10")
    shade = np.ones((segment.rows, segment.cols, 3))
    for r in range(segment.rows):
        for c in range(segment.cols):
            k = int(grid[r, c])
            if k in common:
                shade[r, c] = colours(common.index(k))[:3]
            axes[1].text(c, r, words[k][:6], ha="center", va="center", fontsize=5.5)
    axes[1].imshow(shade, alpha=0.55)
    axes[1].set(xticks=[], yticks=[], title=title)
    plt.tight_layout()
    plt.show()


def zoo_knockout(adapter, pairs: list, question: Callable, colour_words: list[str], attention_knockout: Callable,
                 batch_size: int = 8) -> list[float]:
    """Colour accuracy with every text position blocked from every image token from layer L on, for each L."""
    size = adapter.family.image_size
    ids = t.tensor(adapter.word_ids(colour_words), device=adapter.device)
    batches = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        batch = adapter.prepare([render_scene(p.shapes, size) for p in chunk], [question(p) for p in chunk])
        seq = batch["input_ids"].shape[1]
        text = t.arange(int(batch["image_pos"][0, -1]) + 1, seq, device=adapter.device).expand(len(chunk), -1)
        truth = t.stack([ids[colour_words.index(p.target.colour.capitalize())] for p in chunk])
        batches.append((batch, text, truth))
    curve = []
    for start in list(range(adapter.n_layers)) + [adapter.n_layers]:
        correct = []
        for batch, text, truth in batches:
            logits = attention_knockout(adapter, batch, batch["image_pos"], text, range(start, adapter.n_layers))
            correct.append((ids[logits[:, ids].argmax(-1)] == truth).float())
        curve.append(t.cat(correct).mean().item())
    return curve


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


READER_COLOURS = {"logit lens": "#1d3557", "contextual": "#2a9d8f", "patchscope": "#e76f51"}


def plot_readers(table: dict[int, dict[str, float]], k: int):
    """Local hit rate by layer for each reader (solid), with its controls (faint), and broad hits on background tokens."""
    layers = sorted(table)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, reader in zip(axes, READER_COLOURS):
        colour = READER_COLOURS[reader]
        ax.plot(layers, [table[l][f"{reader}: local"] for l in layers], color=colour, lw=2.4, marker="o", label="object tokens, local hit")
        ax.plot(layers, [table[l][f"{reader}: broad"] for l in layers], color=colour, lw=1.2, alpha=0.6, label="object tokens, broad hit")
        ax.plot(layers, [table[l][f"{reader}: background, broad"] for l in layers], color=colour, lw=1.2, ls="--", label="background tokens, broad hit")
        ax.plot(layers, [table[l][f"{reader}: shuffled labels"] for l in layers], color="#6c757d", lw=1.0, ls=":", label="shuffled labels")
        ax.plot(layers, [table[l][f"{reader}: random states"] for l in layers], color="#6c757d", lw=1.0, ls="-.", label="norm-matched random states")
        ax.axhline(k / 80, color="#adb5bd", lw=0.8)
        ax.set(title=reader, xlabel="layer", ylim=(0, 1))
    axes[0].set_ylabel(f"hit rate at top {k} of 80")
    axes[0].legend(fontsize=7.5, loc="upper left")
    plt.tight_layout()
    plt.show()


def description_vs_use(adapter, photos, class_names, ids, lens_layer, mask_to_positions, lens_scores, knockout_keys,
                       batch_size: int = 8, seed: int = 0) -> dict[str, tuple[float, float]]:
    """
    Ask each photo for its main object; score the log-probability of the right class among the 80 candidates; block
    the text (all layers) from groups of image tokens chosen with your logit lens at `lens_layer`. Returns
    {group: (mean log-prob, mean drop from no blocking)}.
    """
    question = "What is the main object in this image? Answer with one word."
    groups = ["none", "lens-hit object tokens", "lens-miss object tokens", "background", "all object tokens", "all image"]
    out = {g: [] for g in groups}
    rng = np.random.default_rng(seed)
    for i in range(0, len(photos), batch_size):
        chunk = photos[i : i + batch_size]
        batch = adapter.prepare([p.image for p in chunk], [question] * len(chunk))
        seq = batch["input_ids"].shape[1]
        text = t.arange(int(batch["image_pos"][0, -1]) + 1, seq, device=adapter.device)
        label = t.tensor([class_names.index(p.main) for p in chunk], device=adapter.device)

        def log_prob(logits):
            scores = logits[:, ids.flatten().to(logits.device)].view(len(chunk), *ids.shape).max(-1).values
            return scores.log_softmax(-1)[t.arange(len(chunk)), label]

        logits, cache = adapter.run(batch, cache=[lens_layer], return_cache=True)
        out["none"].append(log_prob(logits))
        chosen = {g: [] for g in groups[1:]}
        for b, p in enumerate(chunk):
            main = int(p.masks.sum((1, 2)).argmax())
            obj = mask_to_positions(p.masks[main], batch["layout"])
            touched = set(mask_to_positions(p.masks.any(0), batch["layout"], min_cover=0.01))
            bg = [c for c in mask_to_positions(np.ones(p.masks.shape[1:], bool), batch["layout"]) if c not in touched]
            states = cache[lens_layer][b, batch["image_pos"][b, obj]]
            hit = (lens_scores(states, adapter.norm, adapter.lm_head, ids).topk(5, -1).indices == label[b]).any(-1).tolist()
            hits = [o for o, h in zip(obj, hit) if h]
            misses = [o for o, h in zip(obj, hit) if not h]
            n = min(len(hits), len(misses), len(bg))
            pick = lambda xs: sorted(rng.choice(xs, size=n, replace=False).tolist()) if n else []
            chosen["lens-hit object tokens"].append(pick(hits))
            chosen["lens-miss object tokens"].append(pick(misses))
            chosen["background"].append(pick(bg))
            chosen["all object tokens"].append(obj)
            chosen["all image"].append(list(range(batch["n_image_tokens"])))
        for g, per_row in chosen.items():
            mask = t.zeros(len(chunk), 1, seq, seq, dtype=t.bool, device=adapter.device)
            for b, cells in enumerate(per_row):
                if cells:
                    src = batch["image_pos"][b, cells]
                    mask[b, 0, text[:, None], src[None, :]] = True
            blocked = adapter.run(batch, attn_edits={l: (lambda probs: knockout_keys(probs, mask)) for l in range(adapter.n_layers)})
            out[g].append(log_prob(blocked))
        del cache
    base = t.cat(out["none"])
    return {g: (t.cat(v).mean().item(), (t.cat(v) - base).mean().item()) for g, v in out.items()}
