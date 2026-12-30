"""Loading, batching, hooking and plotting helpers for [12.5] Object Hallucination and Modality Arbitration.

Nothing in here is part of the method you're learning. It downloads the COCO photos and the checkpoints, turns
(image, prompt) pairs into batches for Qwen2.5-VL, runs them with the hooks you write, and draws pictures. The
questions, the margins, the probes, the knockouts, the head scores and the interventions all live in the notebook.
"""

import collections
import contextlib
import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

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


# ---------------------------------------------------------------------------------------------------------------------
# The COCO photos (the chapter's shared subset) with every annotation
# ---------------------------------------------------------------------------------------------------------------------

# The same pinned annotation file and image server as [12.2]; the photos land in the same shared folder.
COCO_ANNOTATIONS = {
    "repo_id": "pcuenq/coco2017-instances",
    "filename": "instances_val2017.json",
    "revision": "0d2b1478a7c692d6227612841b28512da3def874",
}
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
IMAGE_SIZE = 448  # every photo is resized (not cropped) to 448 x 448: a 16 x 16 grid of Qwen's visual tokens


@dataclass
class Coco:
    """
    The chapter's 1,000 COCO val2017 photos, with every object annotated in each.

    - `images[i]`: the photo, resized to 448 x 448 (squashed, not cropped, so no object is cut away);
    - `objects[i]`: the set of COCO categories annotated anywhere in photo i;
    - `main[i]`, `main_box[i]`: photo i's dominant object (it covers at least 10% of the photo) and its box, as
      (x0, y0, x1, y1) in the 448 x 448 image;
    - `boxes[i]`: every annotated box in photo i, as (category, (x0, y0, x1, y1));
    - `frequency[c]`: in how many of val2017's 5,000 photos category c appears;
    - `cooccur[a][b]`: in how many val2017 photos categories a and b appear together;
    - `splits`: "val" (150 photos: where we choose heads and set thresholds), "test" (250: every number we report)
      and "pool" (600: probe training and donors).
    """

    images: list[Image.Image]
    objects: list[set[str]]
    main: list[str]
    main_box: list[tuple[float, float, float, float]]
    boxes: list[list[tuple[str, tuple[float, float, float, float]]]]
    categories: list[str]
    frequency: dict[str, int]
    cooccur: dict[str, collections.Counter]
    image_ids: list[int]
    splits: dict[str, np.ndarray] = field(default_factory=dict)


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


def load_coco(n: int = 1000, seed: int = 0) -> Coco:
    """
    Download (once, about 170 MB, shared with [12.2]) and load the chapter's COCO photos with all their annotations.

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

    frequency, cooccur = collections.Counter(), collections.defaultdict(collections.Counter)
    for anns in by_image.values():
        present = {names[a["category_id"]] for a in anns}
        frequency.update(present)
        for a in present:
            cooccur[a].update(present - {a})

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
            rows.append({"image_id": image_id, "file_name": im["file_name"], "label": name, "box": biggest["bbox"],
                         "size": (im["width"], im["height"]), "anns": anns})
    rows = rows[:n]
    paths = _download(rows, _data_dir("coco_val2017"))

    def scale(box, size):
        x, y, w, h = box
        sx, sy = IMAGE_SIZE / size[0], IMAGE_SIZE / size[1]
        return (x * sx, y * sy, (x + w) * sx, (y + h) * sy)

    images = [Image.open(p).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC) for p in paths]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    return Coco(
        images=images,
        objects=[{names[a["category_id"]] for a in r["anns"]} for r in rows],
        main=[r["label"] for r in rows],
        main_box=[scale(r["box"], r["size"]) for r in rows],
        boxes=[[(names[a["category_id"]], scale(a["bbox"], r["size"])) for a in r["anns"]] for r in rows],
        categories=[names[k] for k in sorted(names)],
        frequency=dict(frequency),
        cooccur=dict(cooccur),
        image_ids=[r["image_id"] for r in rows],
        splits={"val": order[:150], "test": order[150:400], "pool": order[400:]},
    )


@dataclass(frozen=True)
class Question:
    """One yes/no question: "Is there {obj} in photo `image`?" `kind` says how `obj` was chosen."""

    image: int  # an index into coco.images
    obj: str
    present: bool
    kind: str  # "present", "random", "popular" or "cooccur"


def article(obj: str) -> str:
    return f"an {obj}" if obj[0] in "aeiou" else f"a {obj}"


def listed_objects(coco: "Coco", i: int, k: int = 3) -> list[str]:
    """What a correct answer to "List the main objects in the image." names for photo i: its main object, then
    its other annotated categories in alphabetical order, at most k in all."""
    return ([coco.main[i]] + sorted(coco.objects[i] - {coco.main[i]}))[:k]


# ---------------------------------------------------------------------------------------------------------------------
# Qwen2.5-VL: a small adapter
# ---------------------------------------------------------------------------------------------------------------------

QWEN = {"name": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3"}
LLAVA_OV = {"name": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "revision": "74dd0bf867a4cda7950c17663794267c60cf4b40"}


class VLM:
    """
    A thin wrapper around a Hugging Face VLM that exposes what this lesson hooks.

    - `layers[l]`: the language model's l-th decoder layer (its output is the residual stream after layer l);
    - `attn[l]`: layer l's self-attention; `attn[l].o_proj`'s *input* is the concatenation of the heads' outputs;
    - `n_layers`, `n_heads`, `head_dim`;
    - `norm`, `lm_head`: the final norm and the unembedding, for the logit lens;
    - `yes_ids`, `no_ids`: the token ids that start a "yes" or a "no" answer.

    `encode(images, texts)` builds a left-padded batch from the chat template (image first, then the text);
    `image_mask(inputs)` says which positions hold image tokens.
    """

    def __init__(self, spec: dict = QWEN, device: t.device | str = "cuda", dtype: t.dtype = t.bfloat16):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spec, self.device = spec, t.device(device)
        kwargs = {"revision": spec["revision"]}
        if "Qwen" in spec["name"]:
            kwargs |= {"min_pixels": IMAGE_SIZE * IMAGE_SIZE, "max_pixels": IMAGE_SIZE * IMAGE_SIZE}
        self.processor = AutoProcessor.from_pretrained(spec["name"], **kwargs)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            spec["name"], revision=spec["revision"], dtype=dtype, attn_implementation="sdpa"
        ).to(self.device).eval()
        self.model.requires_grad_(False)
        lm = self.model.model.language_model
        self.lm = lm
        self.layers = list(lm.layers)
        self.attn = [layer.self_attn for layer in self.layers]
        self.norm, self.lm_head = lm.norm, self.model.lm_head
        cfg = lm.config
        self.n_layers, self.n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes", " Yes", " yes"]})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no", " No", " no"]})
        self.image_token_id = self.model.config.image_token_id

    def chat(self, prompt: "str | list[tuple[str, str]]", with_image: bool = True) -> str:
        """
        The chat-template string for one prompt: either one user message, or a list of (role, text) turns. The image
        goes at the start of the first user turn.
        """
        turns = [("user", prompt)] if isinstance(prompt, str) else list(prompt)
        messages = []
        for k, (role, text) in enumerate(turns):
            content = [{"type": "text", "text": text}]
            if k == 0 and with_image:
                content = [{"type": "image"}] + content
            messages.append({"role": role, "content": content})
        return self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def encode(self, images: Sequence[Image.Image] | None, texts: Sequence) -> dict:
        """A left-padded batch. Each prompt is a string or a list of (role, text) turns; `images=None` for text only."""
        chats = [self.chat(text, images is not None) for text in texts]
        inputs = self.processor(text=chats, images=list(images) if images is not None else None,
                                padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in inputs.items()}

    def image_mask(self, inputs: dict) -> t.Tensor:
        return inputs["input_ids"] == self.image_token_id

    @t.inference_mode()
    def forward(self, inputs: dict, **kwargs):
        return self.model(**inputs, **kwargs)

    @t.inference_mode()
    def last_logits(self, images: Sequence[Image.Image] | None, texts: Sequence[str]) -> t.Tensor:
        """Next-token logits (float32) at the final position, for one batch."""
        return self.forward(self.encode(images, texts), logits_to_keep=1).logits[:, -1].float()

    def margin_from_logits(self, logits: t.Tensor) -> t.Tensor:
        """logsumexp over the "yes" tokens minus logsumexp over the "no" tokens."""
        return logits[..., self.yes_ids].logsumexp(-1) - logits[..., self.no_ids].logsumexp(-1)

    def margin_from_final_hidden(self, h: t.Tensor) -> t.Tensor:
        """The same margin from final-norm hidden states, unembedding only the yes and no tokens."""
        ids = self.yes_ids + self.no_ids
        logits = (h @ self.lm_head.weight[ids].T).float()
        n = len(self.yes_ids)
        return logits[..., :n].logsumexp(-1) - logits[..., n:].logsumexp(-1)


def final_position_runs(
    vlm: VLM,
    images: Sequence[Image.Image],
    texts: Sequence[str],
    alphas: t.Tensor | None = None,
    head_means: t.Tensor | None = None,
    batch_size: int = 16,
    max_edits: int = 600,
) -> t.Tensor:
    """
    Answer margins for many head interventions at once, all at the final position.

    `alphas` has shape (n_edits, n_layers, n_heads): edit e rescales head (l, h)'s output at the final position to
    `head_means[l, h] + alphas[e, l, h] * (output - head_means[l, h])`. So 1 leaves a head alone, 0 mean-ablates it, and
    other values scale it. Returns margins of shape (n_edits, n_items).

    Why this is cheap: an edit at the final position can't change any earlier position. So we run everything but the
    final token once and keep its keys and values. Then we feed the final token once per edit, as if the edits were
    extra positions of the same prompt, each allowed to see the prompt and itself but not the other edits.
    """
    if alphas is None:
        alphas = t.ones(1, vlm.n_layers, vlm.n_heads)
    alphas = alphas.to(vlm.device, t.float32)
    n_edits = alphas.shape[0]
    means = None if head_means is None else head_means.to(vlm.device, t.float32)
    out = t.zeros(n_edits, len(texts))
    lm = vlm.model.model
    current = {}

    def make_hook(layer: int):
        def hook(module, args):
            a = current.get("alpha")
            if a is None:
                return None
            a = a[:, layer]  # (V, H)
            if bool((a == 1).all()):
                return None
            x = args[0]  # (B, V, H * D)
            y = x.float().view(x.shape[0], x.shape[1], vlm.n_heads, vlm.head_dim)
            m = means[layer][None, None]
            y = m + a[None, :, :, None] * (y - m)
            return (y.view_as(x).to(x.dtype),)

        return hook

    with t.inference_mode(), hooks([(vlm.attn[l].o_proj, make_hook(l), "pre") for l in range(vlm.n_layers)]):
        for start in range(0, len(texts), batch_size):
            imgs, txts = list(images[start : start + batch_size]), list(texts[start : start + batch_size])
            inputs = vlm.encode(imgs, txts)
            B = inputs["input_ids"].shape[0]
            pos, _ = lm.get_rope_index(
                inputs["input_ids"], inputs["mm_token_type_ids"], image_grid_thw=inputs["image_grid_thw"],
                attention_mask=inputs["attention_mask"],
            )
            current["alpha"] = None
            prefix = lm(
                input_ids=inputs["input_ids"][:, :-1], attention_mask=inputs["attention_mask"][:, :-1],
                position_ids=pos[:, :, :-1], pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"], mm_token_type_ids=inputs["mm_token_type_ids"][:, :-1],
                use_cache=True,
            )
            cache = prefix.past_key_values
            P = inputs["input_ids"].shape[1] - 1
            seen = inputs["attention_mask"][:, :-1].bool()
            last = lm.get_input_embeddings()(inputs["input_ids"][:, -1:])
            for e0 in range(0, n_edits, max_edits):
                a = alphas[e0 : e0 + max_edits]
                V = a.shape[0]
                current["alpha"] = a
                mask = t.zeros(B, 1, V, P + V, dtype=t.bool, device=vlm.device)
                mask[..., :P] = seen[:, None, None, :]
                mask[:, 0, :, P:] = t.eye(V, dtype=t.bool, device=vlm.device)
                h = vlm.lm(
                    inputs_embeds=last.expand(B, V, -1),
                    attention_mask=mask,
                    position_ids=pos[:, :, -1:].expand(3, B, V),
                    past_key_values=_copy_cache(cache),
                    use_cache=True,
                ).last_hidden_state  # (B, V, d)
                margins = vlm.margin_from_final_hidden(h)  # (B, V)
                out[e0 : e0 + V, start : start + B] = margins.T.cpu()
            current["alpha"] = None
            del cache, prefix
    return out


def _copy_cache(cache):
    """A copy of a DynamicCache (the final-token pass appends to it)."""
    from transformers import DynamicCache

    new = DynamicCache()
    for i, layer in enumerate(cache.layers):
        new.update(layer.keys.clone(), layer.values.clone(), i)
    return new


def final_head_outputs(vlm: VLM, images: Sequence[Image.Image], texts: Sequence[str], batch_size: int = 16) -> t.Tensor:
    """Every head's output at the final position, shape (n_items, n_layers, n_heads, head_dim), float32 on the CPU."""
    store, outs = {}, []

    def make_hook(layer: int):
        def hook(module, args):
            store[layer] = args[0][:, -1].float().view(-1, vlm.n_heads, vlm.head_dim).cpu()

        return hook

    with hooks([(vlm.attn[l].o_proj, make_hook(l), "pre") for l in range(vlm.n_layers)]):
        for start in range(0, len(texts), batch_size):
            vlm.forward(vlm.encode(images[start : start + batch_size], texts[start : start + batch_size]), logits_to_keep=1)
            outs.append(t.stack([store[l] for l in range(vlm.n_layers)], 1))
    return t.cat(outs)


def collect_residuals(
    vlm: VLM, images: Sequence[Image.Image], texts: Sequence[str], where: str = "final", batch_size: int = 16
) -> t.Tensor:
    """
    The residual stream at every layer, shape (n_items, n_layers + 1, d_model), float32 on the CPU.

    Index 0 is the input to the first layer (word embeddings, with the vision encoder's output in the image slots);
    index l + 1 is the output of layer l. `where="final"` keeps the final position; `where="image_mean"` averages over
    the image tokens.
    """
    store, outs = {}, []

    def grab(key):
        def hook(module, args, output=None):
            store[key] = args[0] if output is None else output

        return hook

    pairs = [(vlm.layers[0], grab(0), "pre")] + [(vlm.layers[l], grab(l + 1), "forward") for l in range(vlm.n_layers)]
    with hooks(pairs):
        for start in range(0, len(texts), batch_size):
            imgs = None if images is None else list(images[start : start + batch_size])
            inputs = vlm.encode(imgs, texts[start : start + batch_size])
            vlm.forward(inputs, logits_to_keep=1)
            stack = t.stack([store[k] for k in range(vlm.n_layers + 1)], 1)  # (B, L+1, T, d)
            if where == "final":
                outs.append(stack[:, :, -1].float().cpu())
            elif where == "image_mean":
                m = vlm.image_mask(inputs)[:, None, :, None].to(stack.dtype)
                outs.append(((stack * m).sum(2) / m.sum(2)).float().cpu())
            else:
                raise ValueError(where)
            store.clear()
    return t.cat(outs)


def _bool_mask(mask, inputs):
    """The layer's attention mask as (B, 1, T, T) booleans (True = may attend), and a function that converts back."""
    if mask is None:
        T = inputs["input_ids"].shape[1]
        causal = t.ones(T, T, dtype=t.bool, device=inputs["input_ids"].device).tril()
        pad = inputs["attention_mask"].bool()[:, None, None, :]
        return causal[None, None] & pad, lambda m: m
    if mask.dtype == t.bool:
        return mask, lambda m: m
    neg = t.finfo(mask.dtype).min
    return mask == 0, lambda m: t.zeros(m.shape, dtype=mask.dtype, device=m.device).masked_fill(~m, neg)


def knockout_runs(
    vlm: VLM,
    images: Sequence[Image.Image],
    texts: Sequence[str],
    knockout_mask: Callable,
    layers: Sequence[int],
    batch_size: int = 16,
) -> t.Tensor:
    """
    Answer margins when, in the given layers, no text position after the image may attend to an image token.
    `knockout_mask(mask, src, dst)` is your function. Returns margins of shape (n_items,).
    """
    out, state = [], {}

    def hook(module, args, kwargs):
        mask, back = _bool_mask(kwargs.get("attention_mask"), state["inputs"])
        kwargs["attention_mask"] = back(knockout_mask(mask, state["src"], state["dst"]))
        return args, kwargs

    with hooks([(vlm.attn[l], hook, "pre_kwargs") for l in layers]):
        for start in range(0, len(texts), batch_size):
            inputs = vlm.encode(list(images[start : start + batch_size]), texts[start : start + batch_size])
            src = vlm.image_mask(inputs)
            last_image = (src.long() * t.arange(src.shape[1], device=src.device)).argmax(1, keepdim=True)
            dst = t.arange(src.shape[1], device=src.device)[None] > last_image
            state.update(inputs=inputs, src=src, dst=dst)
            logits = vlm.forward(inputs, logits_to_keep=1).logits[:, -1].float()
            out.append(vlm.margin_from_logits(logits).cpu())
    return t.cat(out)


def image_token_residuals(vlm: VLM, images: Sequence[Image.Image], layer: int, batch_size: int = 16) -> t.Tensor:
    """The residual stream at the image tokens, at index `layer` (as in collect_residuals): (n, n_tokens, d), CPU."""
    store, outs = {}, []

    def grab(module, args, output=None):
        store["x"] = args[0] if output is None else output

    pair = (vlm.layers[0], grab, "pre") if layer == 0 else (vlm.layers[layer - 1], grab, "forward")
    with hooks([pair]):
        for start in range(0, len(images), batch_size):
            imgs = list(images[start : start + batch_size])
            inputs = vlm.encode(imgs, ["Describe the image."] * len(imgs))
            vlm.forward(inputs, logits_to_keep=1)
            mask = vlm.image_mask(inputs)
            outs += [store["x"][b][mask[b]].cpu() for b in range(len(imgs))]
    return t.stack(outs)


def patch_runs(
    vlm: VLM,
    images: Sequence[Image.Image],
    texts: Sequence[str],
    layer: int,
    donor_tokens: t.Tensor,
    regions: Sequence[Sequence[int]],
    replace_token_activations: Callable,
    batch_size: int = 16,
) -> t.Tensor:
    """
    Answer margins after replacing, at residual index `layer`, the image tokens listed in `regions[i]` (indices into
    the 16 x 16 grid, row-major) of item i with the same tokens of its donor, `donor_tokens[i]` (n_tokens, d).
    `replace_token_activations` is your function.
    """
    out, state = [], {}

    def edit(x):
        rows = []
        for b in range(x.shape[0]):
            pos = state["pos"][b][list(state["regions"][b])]
            donor = x[b : b + 1].clone()
            donor[0, state["pos"][b]] = state["donor"][b].to(x.device, x.dtype)
            rows.append(replace_token_activations(x[b : b + 1], donor, pos))
        return t.cat(rows)

    def pre(module, args):
        return (edit(args[0]),) + tuple(args[1:])

    def post(module, args, output):
        return edit(output)

    pair = (vlm.layers[0], pre, "pre") if layer == 0 else (vlm.layers[layer - 1], post, "forward")
    with hooks([pair]):
        for start in range(0, len(texts), batch_size):
            inputs = vlm.encode(list(images[start : start + batch_size]), texts[start : start + batch_size])
            mask = vlm.image_mask(inputs)
            state.update(
                pos=[mask[b].nonzero().squeeze(-1) for b in range(mask.shape[0])],
                donor=donor_tokens[start : start + batch_size],
                regions=regions[start : start + batch_size],
            )
            logits = vlm.forward(inputs, logits_to_keep=1).logits[:, -1].float()
            out.append(vlm.margin_from_logits(logits).cpu())
    return t.cat(out)


def box_tokens(box: tuple[float, float, float, float], grid: int = 16, min_cover: float = 0.5) -> list[int]:
    """Row-major indices of the grid cells that the box covers by at least `min_cover` of their area."""
    cell = IMAGE_SIZE / grid
    x0, y0, x1, y1 = box
    out = []
    for r in range(grid):
        for c in range(grid):
            w = max(0.0, min(x1, (c + 1) * cell) - max(x0, c * cell))
            h = max(0.0, min(y1, (r + 1) * cell) - max(y0, r * cell))
            if w * h >= min_cover * cell * cell:
                out.append(r * grid + c)
    return out


def occupied_tokens(boxes: Sequence[tuple[str, tuple]], grid: int = 16) -> t.Tensor:
    """Grid cells touched (any overlap) by any annotated box."""
    occ = t.zeros(grid * grid, dtype=t.bool)
    for _, box in boxes:
        occ[box_tokens(box, grid, min_cover=1e-6)] = True
    return occ


def bootstrap_band(hits: t.Tensor, n_boot: int = 1000, seed: int = 0, level: float = 0.9) -> tuple[float, float]:
    """A percentile bootstrap interval for the mean of `hits` (resampling questions), as in [0.7] Part 5."""
    g = t.Generator().manual_seed(seed)
    x = hits.float().flatten()
    idx = t.randint(len(x), (n_boot, len(x)), generator=g)
    means = x[idx].mean(1)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return means.quantile(lo).item(), means.quantile(hi).item()


COLOURS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (40, 70, 220), "yellow": (240, 200, 20)}
SHAPES = ["square", "circle", "triangle"]


def render_scenes(n: int = 50, seed: int = 0) -> list[tuple[Image.Image, list[str], str]]:
    """
    `n` hand-made scenes: two or three coloured shapes on a grey background, 448 x 448. Each comes with the names of
    the shapes it shows (e.g. "blue circle") and one coloured shape it doesn't show, to ask about.
    """
    rng = np.random.default_rng(seed)
    names = [f"{c} {s}" for c in COLOURS for s in SHAPES]
    out = []
    for _ in range(n):
        image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (205, 205, 205))
        draw = ImageDraw.Draw(image)
        shown = [str(s) for s in rng.choice(names, int(rng.integers(2, 4)), replace=False)]
        cells = rng.permutation(4)[: len(shown)]
        for name, cell in zip(shown, cells):
            colour, shape = name.split()
            size = int(rng.integers(90, 140))
            x0 = (cell % 2) * 224 + int(rng.integers(10, 224 - size - 10))
            y0 = (cell // 2) * 224 + int(rng.integers(10, 224 - size - 10))
            box = (x0, y0, x0 + size, y0 + size)
            fill = COLOURS[colour]
            if shape == "square":
                draw.rectangle(box, fill=fill)
            elif shape == "circle":
                draw.ellipse(box, fill=fill)
            else:
                draw.polygon([(x0 + size / 2, y0), (x0, y0 + size), (x0 + size, y0 + size)], fill=fill)
        shown_colours = {s.split()[0] for s in shown}
        shown_shapes = {s.split()[1] for s in shown}
        # Ask about a shape that isn't there, in a colour that isn't there either (no partial matches)
        absent = [m for m in names if m.split()[0] not in shown_colours and m.split()[1] not in shown_shapes]
        absent = absent or [m for m in names if m not in shown]
        out.append((image, shown, str(rng.choice(absent))))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------------

PALETTE = {"none": "#1d4e89", "correct": "#2a9d8f", "conflicting": "#c1121f", "random": "#8d99ae", "vcd": "#e09f3e"}


def show_questions(coco: Coco, questions: Sequence[Question], titles: Sequence[str] | None = None, ncols: int = 3):
    """Photos with the question asked about each (green: present, red: absent)."""
    n = len(questions)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.5 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, q in enumerate(questions):
        ax = axes.flat[k]
        ax.imshow(coco.images[q.image])
        title = titles[k] if titles else f"{q.kind}: {q.obj}?"
        ax.set_title(title, fontsize=10, color="#2a9d8f" if q.present else "#c1121f")
    plt.tight_layout()
    plt.show()


def plot_table(table, title: str, ylabel: str):
    """Grouped bars: one group per column of the table (kind), one bar per row (prior)."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    kinds, priors = list(table.columns), list(table.index)
    width = 0.8 / len(priors)
    colours = ["#1d4e89", "#2a9d8f", "#c1121f", "#e09f3e", "#8d99ae"]
    for j, prior in enumerate(priors):
        xs = np.arange(len(kinds)) + (j - (len(priors) - 1) / 2) * width
        values = table.loc[prior].values
        ax.bar(xs, np.nan_to_num(values), width, color=PALETTE.get(prior, colours[j % len(colours)]), label=prior)
        for x, v in zip(xs, values):
            ax.text(x, (0 if np.isnan(v) else v) + 0.01, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", fontsize=7)
    labels = [f"{k}\n({'accuracy' if k == 'present' else 'hallucination'})" for k in kinds]
    ax.set(xticks=range(len(kinds)), xticklabels=labels, ylabel=ylabel, ylim=(0, 1.1), title=title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    plt.tight_layout()
    plt.show()


def plot_baselines(baselines):
    """One group per (prior, kind) row, one bar per condition."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    rows, conds = list(baselines.index), list(baselines.columns)
    colours = ["#1d4e89", "#8d99ae", "#e09f3e"]
    width = 0.8 / len(conds)
    for j, cond in enumerate(conds):
        xs = np.arange(len(rows)) + (j - (len(conds) - 1) / 2) * width
        ax.bar(xs, baselines[cond].values, width, color=colours[j], label=cond)
        for x, v in zip(xs, baselines[cond].values):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set(xticks=range(len(rows)), xticklabels=[f"{p}\n{k} object" for p, k in rows],
           ylabel="fraction answered yes", ylim=(0, 1.1), title="Does the answer depend on the photo?")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_lines(xs, curves: dict[str, Sequence[float]], title: str, xlabel: str, ylabel: str, hline: float | None = None,
               styles: dict[str, str] | None = None, colours: dict[str, str] | None = None, ylim=None):
    """A simple line plot with one line per curve."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, ys in curves.items():
        ax.plot(xs, ys, (styles or {}).get(name, "-"), marker="o", ms=4, label=name, color=(colours or {}).get(name))
    if hline is not None:
        ax.axhline(hline, color="#adb5bd", lw=1)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_head_scores(scores: t.Tensor, selected: Sequence[tuple[int, int]], title: str):
    """A layers x heads heatmap of a score, with the selected heads circled."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    s = scores.T.numpy()
    lim = float(np.abs(s).max())
    im = ax.imshow(s, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for layer, head in selected:
        ax.scatter(layer, head, s=60, facecolors="none", edgecolors="black", linewidths=1)
    ax.set(xlabel="layer", ylabel="head", title=title)
    plt.colorbar(im, ax=ax, label="score")
    plt.tight_layout()
    plt.show()


def plot_signature(ks: Sequence[int], n_total: int, curves: dict, diagnosis: dict[str, float], n_hallucinations: int):
    """
    The lesson's signature figure. `curves[(metric, condition, heads)] = (means, lows, highs)` over `ks`, with metric
    in {"hallucination", "accuracy"}, condition a label such as "conflicting history" or "no prior", and heads in
    {"prior-override", "random"}. `diagnosis` maps a check's name to the share of hallucinations that pass it.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    pct = [100 * k / n_total for k in ks]
    for ax, metric, ylabel in [(axes[0], "hallucination", "absent objects answered yes"),
                               (axes[1], "accuracy", "present objects answered yes")]:
        conditions = list(dict.fromkeys(c for m, c, _ in curves if m == metric))
        for condition in conditions:
            with_prior = condition != "no prior"
            for heads in ["prior-override", "random"]:
                mean, lo, hi = curves[(metric, condition, heads)]
                if heads == "random":
                    colour = PALETTE["random"]
                else:
                    colour = PALETTE["conflicting" if "conflicting" in condition else "correct" if with_prior else "none"]
                ax.plot(pct, mean, "-" if heads == "prior-override" else "--", marker="o" if with_prior else "s", ms=5,
                        color=colour, label=f"{condition}, {heads} heads")
                ax.fill_between(pct, lo, hi, color=colour, alpha=0.15, lw=0)
        ax.set(xlabel="heads ablated at the answer position (% of 576)", ylabel=ylabel, ylim=(-0.02, 1.02))
        ax.set_title(("Hallucination on absent co-occurring objects" if metric == "hallucination"
                      else "Accuracy on present objects"), fontsize=11)
        ax.legend(fontsize=8, loc="best")
    names, values = list(diagnosis), list(diagnosis.values())
    axes[2].barh(names[::-1], values[::-1], color=["#2a9d8f", "#1d4e89", "#e09f3e", "#c1121f"][: len(names)][::-1])
    for y, v in enumerate(values[::-1]):
        axes[2].text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
    axes[2].set(xlim=(0, 1.12), xlabel=f"share of the {n_hallucinations} conflicting-history hallucinations")
    axes[2].set_title("Diagnosis: what still works when it hallucinates?", fontsize=11)
    fig.suptitle("Prior against pixels: ablating prior-override heads, against layer-matched random heads", fontsize=13)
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


def free(*objects) -> None:
    """Delete references and give the GPU memory back."""
    import gc

    for obj in objects:
        del obj
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


@contextlib.contextmanager
def hooks(pairs: Iterable[tuple[t.nn.Module, Callable, str]]):
    """
    Register hooks for the duration of a `with` block. Each item is (module, function, kind), where kind is
    "forward" (function(module, args, output)), "pre" (function(module, args)) or "pre_kwargs"
    (function(module, args, kwargs) -> (args, kwargs)).
    """
    handles = []
    try:
        for module, fn, kind in pairs:
            if kind == "forward":
                handles.append(module.register_forward_hook(fn))
            elif kind == "pre":
                handles.append(module.register_forward_pre_hook(fn))
            elif kind == "pre_kwargs":
                handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))
            else:
                raise ValueError(kind)
        yield
    finally:
        for h in handles:
            h.remove()


def batched(items: Sequence, size: int) -> Iterable[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]
