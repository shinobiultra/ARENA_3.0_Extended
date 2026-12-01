"""Plumbing for [13.1] Diffusion Models and Cross-Attention Attribution: the toy scenes, the tiny UNet, Stable Diffusion
loading and capture, the studies that run your functions, and plots.

The methods the lesson teaches (the noising step, the loss, the samplers, cross-attention, aggregation, IoU, colour masks)
are written by you in the notebook. This module only runs them: the study functions take a `learner` namespace holding your
functions and call them.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------------------------------------------
# Toy scenes: a described object and an unmentioned distractor, with exact masks
# ---------------------------------------------------------------------------------------------------------------

COLOUR_NAMES = ("red", "green", "blue", "yellow")
SHAPE_NAMES = ("circle", "square", "triangle")
NULL_COLOUR, NULL_SHAPE = 4, 3  # the "no word" ids used for classifier-free guidance
PALETTE = t.tensor([[0.95, 0.10, 0.10], [0.10, 0.80, 0.20], [0.15, 0.25, 0.95], [0.95, 0.90, 0.10]])
IMAGE_SIZE = 32
BACKGROUND = 0.08


def _shape_mask(shape: t.Tensor, cx: t.Tensor, cy: t.Tensor, r: t.Tensor, ys: t.Tensor, xs: t.Tensor) -> t.Tensor:
    """Boolean masks [n, 32, 32] of a circle, square or upright triangle centred at (cx, cy)."""
    dx, dy, r = xs[None] - cx[:, None, None], ys[None] - cy[:, None, None], r[:, None, None]
    circle = dx**2 + dy**2 <= r**2
    square = (dx.abs() <= 0.85 * r) & (dy.abs() <= 0.85 * r)
    triangle = (dy >= -r) & (dy <= r) & (dx.abs() <= 0.5 * (dy + r))
    kind = shape[:, None, None]
    return t.where(kind == 0, circle, t.where(kind == 1, square, triangle))


def make_scenes(n: int, generator: t.Generator, device: str | t.device = "cpu"):
    """Draw n scenes, each with the object the prompt names and a different object on the other side of the image.

    Returns images [n, 3, 32, 32] in [-1, 1], masks [n, 2, 32, 32] (0: the named object, 1: the distractor),
    and the named object's colour and shape ids [n].
    """
    ys, xs = t.meshgrid(t.arange(IMAGE_SIZE, device=device).float(), t.arange(IMAGE_SIZE, device=device).float(), indexing="ij")
    rand = lambda *shape: t.rand(*shape, generator=generator, device=device)  # noqa: E731
    colour = t.randint(0, 4, (n,), generator=generator, device=device)
    shape = t.randint(0, 3, (n,), generator=generator, device=device)
    distractor_colour = (colour + t.randint(1, 4, (n,), generator=generator, device=device)) % 4
    distractor_shape = (shape + t.randint(1, 3, (n,), generator=generator, device=device)) % 3
    named_on_left = rand(n) < 0.5

    def place(left: t.Tensor):
        cx = t.where(left, 6 + 5 * rand(n), 21 + 5 * rand(n))
        return cx, 9 + 14 * rand(n), 4 + 2.5 * rand(n)

    named = _shape_mask(shape, *place(named_on_left), ys, xs)
    other = _shape_mask(distractor_shape, *place(~named_on_left), ys, xs)
    palette = PALETTE.to(device)
    image = t.full((n, 3, IMAGE_SIZE, IMAGE_SIZE), BACKGROUND, device=device)
    image = t.where(other[:, None], palette[distractor_colour][:, :, None, None], image)
    image = t.where(named[:, None], palette[colour][:, :, None, None], image)
    return image * 2 - 1, t.stack([named, other], 1), colour, shape


def palette_pixels(images: t.Tensor, colour: t.Tensor, tolerance: float = 0.35) -> t.Tensor:
    """Boolean [n, 32, 32]: pixels of generated images closest to (and within `tolerance` of) each image's named colour."""
    x = (images + 1) / 2
    distance = ((x[:, None] - PALETTE.to(x.device)[None, :, :, None, None]) ** 2).sum(2).sqrt()
    nearest = t.where(distance.min(1).values < tolerance, distance.argmin(1), t.full_like(distance[:, 0], -1, dtype=t.long))
    return nearest == colour.view(-1, 1, 1)


def distractor_pixels(images: t.Tensor, colour: t.Tensor, tolerance: float = 0.35) -> t.Tensor:
    """Boolean [n, 32, 32]: pixels of some *other* palette colour (what the generated image's unnamed object looks like)."""
    x = (images + 1) / 2
    distance = ((x[:, None] - PALETTE.to(x.device)[None, :, :, None, None]) ** 2).sum(2).sqrt()
    near = distance.min(1).values < tolerance
    return near & (distance.argmin(1) != colour.view(-1, 1, 1))


# ---------------------------------------------------------------------------------------------------------------
# The tiny conditional UNet (everything except the cross-attention block, which you write)
# ---------------------------------------------------------------------------------------------------------------


def timestep_embedding(timesteps: t.Tensor, dim: int) -> t.Tensor:
    """Sinusoidal embedding of the integer timestep: [batch] -> [batch, dim]."""
    half = dim // 2
    freqs = t.exp(-math.log(10000) * t.arange(half, device=timesteps.device) / half)
    angles = timesteps[:, None].float() * freqs[None]
    return t.cat([angles.sin(), angles.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, time_dim: int):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, channels_in), nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(8, channels_out), nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.time = nn.Linear(time_dim, channels_out)
        self.skip = nn.Conv2d(channels_in, channels_out, 1) if channels_in != channels_out else nn.Identity()

    def forward(self, x: t.Tensor, time_embedding: t.Tensor) -> t.Tensor:
        h = self.conv1(F.silu(self.norm1(x))) + self.time(time_embedding)[:, :, None, None]
        return self.conv2(F.silu(self.norm2(h))) + self.skip(x)


class SpatialCrossAttention(nn.Module):
    """Flatten the feature map into one token per pixel, call your cross-attention, add it back."""

    def __init__(self, cross_attention_cls, channels: int, text_dim: int, heads: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = cross_attention_cls(channels, text_dim, heads)

    def forward(self, x: t.Tensor, text: t.Tensor) -> t.Tensor:
        batch, channels, height, width = x.shape
        pixels = self.norm(x).flatten(2).transpose(1, 2)  # [batch, height * width, channels]
        out = self.attn(pixels, text)
        return x + out.transpose(1, 2).reshape(batch, channels, height, width)


class TextEncoder(nn.Module):
    """Three key positions per prompt: a learned start token, the colour word and the shape word.

    Colour id 4 and shape id 3 are the "no word" ids, used for the unguided half of classifier-free guidance.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.colour, self.shape = nn.Embedding(5, dim), nn.Embedding(4, dim)
        self.start = nn.Parameter(t.randn(dim) * 0.02)

    def forward(self, colour: t.Tensor, shape: t.Tensor) -> t.Tensor:
        start = self.start.expand(colour.shape[0], -1)
        return t.stack([start, self.colour(colour), self.shape(shape)], 1)


class TinyUNet(nn.Module):
    """A 1.4M-parameter conditional UNet for 32 x 32 images with cross-attention at 16 x 16 and 8 x 8 (five layers)."""

    TOKENS = ("start", "colour", "shape")

    def __init__(self, cross_attention_cls, base: int = 32, text_dim: int = 64, heads: int = 4):
        super().__init__()
        c1, c2, c3, time_dim = base, base * 2, base * 4, base * 4
        self.base = base
        self.time = nn.Sequential(nn.Linear(base, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.text = TextEncoder(text_dim)
        self.inc = nn.Conv2d(3, c1, 3, padding=1)
        self.down1 = ResBlock(c1, c1, time_dim)
        self.down2 = ResBlock(c1, c2, time_dim)
        self.attn_down2 = SpatialCrossAttention(cross_attention_cls, c2, text_dim, heads)
        self.down3 = ResBlock(c2, c3, time_dim)
        self.attn_down3 = SpatialCrossAttention(cross_attention_cls, c3, text_dim, heads)
        self.mid1 = ResBlock(c3, c3, time_dim)
        self.attn_mid = SpatialCrossAttention(cross_attention_cls, c3, text_dim, heads)
        self.mid2 = ResBlock(c3, c3, time_dim)
        self.up3 = ResBlock(c3 + c3, c2, time_dim)
        self.attn_up3 = SpatialCrossAttention(cross_attention_cls, c2, text_dim, heads)
        self.up2 = ResBlock(c2 + c2, c1, time_dim)
        self.attn_up2 = SpatialCrossAttention(cross_attention_cls, c1, text_dim, heads)
        self.up1 = ResBlock(c1 + c1, c1, time_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, c1), nn.SiLU(), nn.Conv2d(c1, 3, 3, padding=1))

    def forward(self, x: t.Tensor, timesteps: t.Tensor, colour: t.Tensor, shape: t.Tensor) -> t.Tensor:
        """Predict the noise in x [batch, 3, 32, 32] at integer timesteps [batch], given the colour and shape ids."""
        time_embedding = self.time(timestep_embedding(timesteps, self.base))
        text = self.text(colour, shape)
        h1 = self.down1(self.inc(x), time_embedding)  # 32 x 32
        h2 = self.attn_down2(self.down2(F.avg_pool2d(h1, 2), time_embedding), text)  # 16 x 16
        h3 = self.attn_down3(self.down3(F.avg_pool2d(h2, 2), time_embedding), text)  # 8 x 8
        m = self.attn_mid(self.mid1(h3, time_embedding), text)
        m = self.mid2(m, time_embedding)
        u = self.attn_up3(self.up3(t.cat([m, h3], 1), time_embedding), text)  # 8 x 8
        u = self.attn_up2(self.up2(t.cat([F.interpolate(u, scale_factor=2), h2], 1), time_embedding), text)  # 16 x 16
        return self.out(self.up1(t.cat([F.interpolate(u, scale_factor=2), h1], 1), time_embedding))

    def cross_attention_layers(self) -> dict[str, nn.Module]:
        """The cross-attention modules in order, by name (these are the objects whose `.attn` your block fills in)."""
        return {name: m.attn for name, m in self.named_children() if isinstance(m, SpatialCrossAttention)}


# ---------------------------------------------------------------------------------------------------------------
# Plots for the toy
# ---------------------------------------------------------------------------------------------------------------


def to_image(x: t.Tensor) -> np.ndarray:
    """[3, H, W] in [-1, 1] -> [H, W, 3] in [0, 1] for imshow."""
    return ((x.detach().cpu().float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()


def show_grid(images: t.Tensor, titles: list[str] | None = None, columns: int = 8, title: str = "", scale: float = 1.2):
    """Show a batch of images [n, 3, H, W] as a grid with one title per image."""
    n = images.shape[0]
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * scale, rows * scale * 1.15), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(to_image(images[i]))
            if titles:
                ax.set_title(titles[i], fontsize=8)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Stable Diffusion 1.5: loading, cross-attention capture and generation
# ---------------------------------------------------------------------------------------------------------------

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SD_STEPS = 20
SD_GUIDANCE = 7.5
KEPT_TOKENS = 24  # we keep the first 24 of the 77 key positions: the start token, the prompt words, the end token and padding


def rgb_to_hsv(rgb: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Hue (degrees, 0-360), saturation and value of RGB pixels in [0, 1]: [..., 3] -> three tensors of shape [...]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    value = rgb.max(-1).values
    chroma = value - rgb.min(-1).values
    saturation = t.where(value > 0, chroma / value.clamp(min=1e-9), t.zeros_like(value))
    c = chroma.clamp(min=1e-9)
    hue = t.where(value == r, ((g - b) / c) % 6, t.where(value == g, (b - r) / c + 2, (r - g) / c + 4)) * 60
    return t.where(chroma > 0, hue, t.zeros_like(hue)), saturation, value


class CrossAttentionStore:
    """Holds what the capture processors see: for every cross-attention call, the prompt branch's attention.

    `calls` is a list of (layer name, denoising step, attention [queries, KEPT_TOKENS]) with the heads already averaged.
    """

    def __init__(self):
        self.calls: list[tuple[str, int, t.Tensor]] = []
        self.step = 0
        self.active = True

    def clear(self) -> None:
        self.calls.clear()
        self.step = 0

    def layer_names(self) -> list[str]:
        seen: dict[str, None] = {}
        for name, _, _ in self.calls:
            seen.setdefault(name, None)
        return list(seen)

    def attention(self, steps: range | None = None, blocks: tuple[str, ...] | None = None) -> list[t.Tensor]:
        """The captured [queries, tokens] maps, optionally only some denoising steps or only some UNet blocks."""
        return [
            a for name, step, a in self.calls
            if (steps is None or step in steps) and (blocks is None or any(b in name for b in blocks))
        ]


class CaptureProcessor:
    """A diffusers attention processor that does ordinary cross-attention and also records the attention probabilities."""

    def __init__(self, name: str, store: CrossAttentionStore):
        self.name, self.store = name, store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        batch, queries, _ = hidden_states.shape
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
        key = attn.head_to_batch_dim(attn.to_k(context))
        value = attn.head_to_batch_dim(attn.to_v(context))
        probs = attn.get_attention_scores(query, key, None)  # [batch * heads, queries, 77]
        if self.store.active:
            prompt_branch = probs.view(batch, attn.heads, queries, -1)[-1]  # the guided batch is [no prompt, prompt]
            self.store.calls.append((self.name, self.store.step, prompt_branch.mean(0)[:, :KEPT_TOKENS].float().cpu()))
        out = attn.batch_to_head_dim(t.bmm(probs, value))
        return attn.to_out[1](attn.to_out[0](out))


def load_sd15(device: str | t.device = "cuda"):
    """Stable Diffusion 1.5 (fp16, pinned revision, 20-step DDIM) with capture processors on every cross-attention layer."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline
    from diffusers.models.attention_processor import AttnProcessor2_0

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_ID, revision=SD_REVISION, dtype=t.float16, variant="fp16", use_safetensors=True,
        safety_checker=None, requires_safety_checker=False,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    store = CrossAttentionStore()
    processors = {
        name: CaptureProcessor(name, store) if name.endswith("attn2.processor") else AttnProcessor2_0()
        for name in pipe.unet.attn_processors
    }
    pipe.unet.set_attn_processor(processors)
    return pipe, store


def generate(pipe, store: CrossAttentionStore, prompt: str, seed: int, capture: bool = True, guidance: float = SD_GUIDANCE):
    """One 512 x 512 image of `prompt` from a fixed seed, capturing the cross-attention of all layers and steps if asked."""
    store.clear()
    store.active = capture

    def count_step(pipeline, i, timestep, kwargs):
        store.step = i + 1
        return kwargs

    generator = t.Generator("cuda" if pipe.device.type == "cuda" else "cpu").manual_seed(seed)
    return pipe(
        prompt, num_inference_steps=SD_STEPS, guidance_scale=guidance, generator=generator, callback_on_step_end=count_step
    ).images[0]


def token_positions(pipe, prompt: str, word: str) -> list[int]:
    """Key positions (start token = 0) of every occurrence of `word` in the prompt, as the CLIP tokenizer splits it."""
    tokens = pipe.tokenizer.tokenize(prompt)
    pieces = pipe.tokenizer.tokenize(word)
    return [
        i + 1 + k for i in range(len(tokens) - len(pieces) + 1) if tokens[i : i + len(pieces)] == pieces for k in range(len(pieces))
    ]


# ---------------------------------------------------------------------------------------------------------------
# The Stable Diffusion study: prompts, generation with capture, scoring
# ---------------------------------------------------------------------------------------------------------------

PROMPT_TEMPLATE = "a {c1} {o1} next to a {c2} {o2}, simple flat illustration on a white background"
THREE_OBJECT_TEMPLATE = "a {c1} ball, a {c2} cube and a {c3} cone, simple flat illustration on a white background"
SD_COLOURS = ("red", "green", "blue", "yellow")
MASK_SIZE = 64  # masks and heat maps are compared at 64 x 64 (the finest cross-attention resolution)
MIN_MASK_FRACTION = 0.005  # a colour counts as drawn only if it fills at least this share of the picture


def sd_prompts() -> list[dict]:
    """Twenty two-object prompts: every ordered pair of distinct colours with a ball first (12), then eight with the cube first."""
    pairs = [(a, b) for a in SD_COLOURS for b in SD_COLOURS if a != b]
    prompts = [dict(colours=(a, b), objects=("ball", "cube")) for a, b in pairs]
    prompts += [dict(colours=(a, b), objects=("cube", "ball")) for a, b in pairs[::3] + pairs[1::3]]
    for p in prompts:
        p["prompt"] = PROMPT_TEMPLATE.format(c1=p["colours"][0], o1=p["objects"][0], c2=p["colours"][1], o2=p["objects"][1])
    return prompts


def three_object_prompts() -> list[dict]:
    """Twenty prompts that name three differently coloured objects (a ball, a cube and a cone)."""
    triples = [(a, b, c) for a in SD_COLOURS for b in SD_COLOURS for c in SD_COLOURS if len({a, b, c}) == 3]
    return [
        dict(colours=tr, objects=("ball", "cube", "cone"), prompt=THREE_OBJECT_TEMPLATE.format(c1=tr[0], c2=tr[1], c3=tr[2]))
        for tr in triples
    ]


class Generation:
    """One generated image with the attention captured while drawing it (stored as float16 to save memory)."""

    def __init__(self, spec: dict, seed: int, image, calls):
        self.spec, self.seed, self.image = spec, seed, image
        self.calls = [(name, step, a.half()) for name, step, a in calls]
        self.pixels = t.tensor(np.asarray(image)).float() / 255  # [512, 512, 3] in [0, 1]

    @property
    def prompt(self) -> str:
        return self.spec["prompt"]

    def attention(self, steps: range | None = None, blocks: tuple[str, ...] | None = None) -> list[t.Tensor]:
        return [
            a for name, step, a in self.calls
            if (steps is None or step in steps) and (blocks is None or any(b in name for b in blocks))
        ]


def generate_all(pipe, store, specs: list[dict], seeds: tuple[int, ...], capture: bool = True, guidance: float = SD_GUIDANCE, desc: str = "generating"):
    """Generate every (prompt, seed) pair; keeps the captured attention for each image when `capture` is true."""
    from tqdm.auto import tqdm

    out = []
    for spec in tqdm(specs, desc=desc):
        for seed in seeds:
            image = generate(pipe, store, spec["prompt"], seed, capture=capture, guidance=guidance)
            out.append(Generation(spec, seed, image, store.calls if capture else []))
    return out


def generate_null(pipe, store, gens: list[Generation]) -> dict[tuple[str, int], Generation]:
    """Draw each image's seed again from an empty prompt, capturing attention: the "no prompt" control. Keyed by (original prompt, seed)."""
    from tqdm.auto import tqdm

    out = {}
    for gen in tqdm(gens, desc="empty-prompt controls"):
        image = generate(pipe, store, "", gen.seed)
        out[(gen.prompt, gen.seed)] = Generation(dict(gen.spec, prompt=""), gen.seed, image, store.calls)
    return out


def run_ablations(learner, pipe, store, gens: list[Generation], function_word: str = "a", guidance: float = SD_GUIDANCE, control: bool = True):
    """Redraw each image from the same seed with one word removed, and measure how much of each named colour disappears.

    Edits: each colour word of the prompt (one at a time), and the first occurrence of `function_word` (a control edit that names no
    colour). One row per (image, colour, edit); only colours that were drawn in the original image are scored.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    rows = []
    for gen in tqdm(gens, desc="removing words"):
        drawn = [learner.colour_mask(gen.pixels, c).float().mean() >= MIN_MASK_FRACTION for c in gen.spec["colours"]]
        edits = [(f"colour word {k}", gen.spec["colours"][k]) for k in range(len(gen.spec["colours"]))] + ([("function word", function_word)] if control else [])
        for edit, word in edits:
            edited = t.tensor(np.asarray(generate(pipe, store, learner.remove_word(gen.prompt, word), gen.seed, capture=False, guidance=guidance))).float() / 255
            for k, colour in enumerate(gen.spec["colours"]):
                if not drawn[k] or (edit.startswith("colour word") and edit != f"colour word {k}"):
                    continue
                rows.append(dict(prompt=gen.prompt, seed=gen.seed, slot=k, colour=colour, edit="colour word" if edit.startswith("colour") else "function word",
                                 effect=float(learner.token_ablation_effect(gen.pixels, edited, colour))))
    return pd.DataFrame(rows)


def downsample_mask(mask: t.Tensor, size: int = MASK_SIZE) -> t.Tensor:
    """A boolean [512, 512] mask as a boolean [size, size] mask: a cell is on if more than half of its pixels are."""
    factor = mask.shape[-1] // size
    return F.avg_pool2d(mask[None, None].float(), factor)[0, 0] > 0.5


def colour_masks(learner, gen: Generation) -> list[t.Tensor]:
    """The [64, 64] mask of each named colour in a generated image, using your `colour_mask`."""
    return [downsample_mask(learner.colour_mask(gen.pixels, c)) for c in gen.spec["colours"]]


def prompt_words(spec: dict) -> list[tuple[str, str]]:
    """(word, role) for each named colour and object, in prompt order."""
    n = len(spec["colours"])
    return [(w, r) for k in range(n) for w, r in ((spec["colours"][k], f"colour {k}"), (spec["objects"][k], f"object {k}"))]


def daam_heatmap(learner, pipe, gen: Generation, word: str, steps: range | None = None, blocks: tuple[str, ...] | None = None, size: int = MASK_SIZE) -> t.Tensor:
    """The heat map of one word of the prompt: your `word_heatmap` over the captured calls (all of them unless restricted)."""
    positions = token_positions(pipe, gen.prompt, word)
    return learner.word_heatmap([a.float() for a in gen.attention(steps, blocks)], positions, size)


def score_daam(learner, pipe, gens: list[Generation], null_gens: dict[tuple[str, int], Generation] | None = None, steps: range | None = None, blocks: tuple[str, ...] | None = None, threshold: float = 0.5, kinds: tuple[str, ...] | None = None):
    """Score every word of every image against the mask of the colour it names (or sits next to).

    One row per (image, object slot, kind): `colour` (the colour word's map against that colour's mask), `object` (the object word's
    map against the same mask), `function` (the word "a" against it), `shuffled` (the colour word's map against the same colour's mask in the
    next image that drew it) and `null` (the map at the colour word's position when the same seed is drawn from an empty prompt).
    Only colours that fill at least MIN_MASK_FRACTION of the picture count as drawn.
    """
    import pandas as pd

    masks = [colour_masks(learner, g) for g in gens]
    nulls = null_gens or {}
    rows = []
    for i, gen in enumerate(gens):
        function_map = daam_heatmap(learner, pipe, gen, "a", steps, blocks) if kinds is None else None
        for k, (colour, obj) in enumerate(zip(gen.spec["colours"], gen.spec["objects"])):
            mask = masks[i][k]
            if mask.float().mean() < MIN_MASK_FRACTION:
                continue
            maps = {"colour": daam_heatmap(learner, pipe, gen, colour, steps, blocks)}
            if kinds is None:
                maps |= {"object": daam_heatmap(learner, pipe, gen, obj, steps, blocks), "function": function_map}
            # the shuffled control pairs this map with the same colour's mask in the next image that drew that colour at this slot
            others = list(range(i + 1, len(gens))) + list(range(i))
            partner = next((j for j in others if gens[j].spec["colours"][k] == colour and gens[j].spec["prompt"] != gen.prompt and masks[j][k].float().mean() >= MIN_MASK_FRACTION), None)
            if partner is not None and kinds is None:
                maps["shuffled"] = maps["colour"]
            null = nulls.get((gen.spec["prompt"], gen.seed))
            if null is not None and kinds is None:
                positions = token_positions(pipe, gen.prompt, colour)
                maps["null"] = learner.word_heatmap([a.float() for a in null.attention(steps, blocks)], positions, MASK_SIZE)
            for kind, heat in maps.items():
                if kinds is not None and kind not in kinds:
                    continue
                target = masks[partner][k] if kind == "shuffled" else mask
                iou = float(learner.mask_iou(heat[None], target[None], threshold)[0])
                rows.append(dict(prompt=gen.prompt, seed=gen.seed, slot=k, colour=colour, kind=kind, iou=iou, mask_fraction=float(mask.float().mean())))
    return pd.DataFrame(rows)


def bootstrap_mean(values, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and a 95% bootstrap interval over the values."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(frame, group: str = "kind", value: str = "iou"):
    """Mean, 95% bootstrap interval and count of `value` for each level of `group`."""
    import pandas as pd

    rows = []
    for level, part in frame.groupby(group, sort=False):
        mean, low, high = bootstrap_mean(part[value])
        rows.append({group: level, "mean": round(mean, 3), "low": round(low, 3), "high": round(high, 3), "n": len(part)})
    return pd.DataFrame(rows).set_index(group)


# ---------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------

BLUE, ORANGE, GREY = "#37688c", "#b64e32", "#8a949c"


def plot_sampler_comparison(drawn: dict[str, t.Tensor], colour: t.Tensor, shape: t.Tensor, columns: int = 12):
    """One row of generated pictures per sampler, one column per prompt."""
    fig, axes = plt.subplots(len(drawn), columns, figsize=(columns * 1.15, len(drawn) * 1.45), squeeze=False)
    for row, (label, images) in enumerate(drawn.items()):
        for col in range(columns):
            ax = axes[row, col]
            ax.imshow(to_image(images[col]))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{COLOUR_NAMES[int(colour[col])]}\n{SHAPE_NAMES[int(shape[col])]}", fontsize=8)
            if col == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.suptitle("The same prompts and starting noise, three samplers")
    plt.tight_layout()
    return fig


def plot_toy_maps(images: t.Tensor, heat: t.Tensor, named: t.Tensor, distractor: t.Tensor, usable: t.Tensor, n: int = 6):
    """Generated picture, then the colour, shape and start-token heat maps (with the named object's outline) for the first n usable images."""
    index = usable.nonzero().flatten()[:n].tolist()
    rows = [("picture", None), ("colour word", 1), ("shape word", 2), ("start token", 0)]
    fig, axes = plt.subplots(len(rows), len(index), figsize=(len(index) * 1.8, len(rows) * 1.9), squeeze=False)
    for col, i in enumerate(index):
        for row, (label, token) in enumerate(rows):
            ax = axes[row, col]
            if token is None:
                ax.imshow(to_image(images[i]))
            else:
                h = heat[i, token].cpu()
                ax.imshow((h - h.min()) / (h.max() - h.min() + 1e-9), cmap="viridis", vmin=0, vmax=1)
                ax.contour(named[i].cpu().float(), levels=[0.5], colors="white", linewidths=1.2)
                ax.contour(distractor[i].cpu().float(), levels=[0.5], colors="red", linewidths=1.2, linestyles="--")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=9)
    fig.suptitle("Toy heat maps (aggregated over steps and layers); white outline = the named object, red dashes = the distractor")
    plt.tight_layout()
    return fig


def overlay(ax, pixels: t.Tensor, heat: t.Tensor, title: str = "") -> None:
    """A picture with a heat map drawn over it (the map rescaled to 0-1)."""
    ax.imshow(pixels.numpy())
    h = F.interpolate(((heat - heat.min()) / (heat.max() - heat.min() + 1e-9))[None, None], size=pixels.shape[:2], mode="bilinear")[0, 0]
    ax.imshow(h.numpy(), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_daam_examples(learner, pipe, gens: list[Generation]):
    """For each generation: the picture, then the heat maps of its two colour words and of the word "a"."""
    fig, axes = plt.subplots(len(gens), 4, figsize=(11, 2.8 * len(gens)), squeeze=False)
    for row, gen in enumerate(gens):
        axes[row, 0].imshow(gen.pixels.numpy())
        axes[row, 0].set_title(gen.prompt.split(",")[0], fontsize=9)
        axes[row, 0].axis("off")
        for col, word in enumerate([gen.spec["colours"][0], gen.spec["colours"][1], "a"], start=1):
            overlay(axes[row, col], gen.pixels, daam_heatmap(learner, pipe, gen, word), f'"{word}"')
    plt.tight_layout()
    return fig


def plot_opener(gen: Generation, heat: t.Tensor, edited: t.Tensor, word: str):
    """The picture, the heat map of `word` over it, and the same seed with that word removed."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    axes[0].imshow(gen.pixels.numpy())
    axes[0].set_title(gen.prompt.split(",")[0], fontsize=10)
    axes[0].axis("off")
    overlay(axes[1], gen.pixels, heat, f'heat map of "{word}"')
    axes[2].imshow(edited.numpy())
    axes[2].set_title(f'same seed, "{word}" removed', fontsize=10)
    axes[2].axis("off")
    plt.tight_layout()
    return fig


def _bars(ax, labels, means, lows, highs, colours):
    x = np.arange(len(labels))
    ax.bar(x, means, color=colours, width=0.7)
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=8)


def plot_signature(toy: dict[str, np.ndarray], sd, removal: dict[str, float] | None = None):
    """The signature figure: heat-map IoU against ground truth with its controls, for the toy (left) and Stable Diffusion (right).

    `toy` maps a label to the per-image IoUs; `sd` is `summarise(...)` of the scored rows (index: kind); `removal` maps a kind to the
    share of the colour that disappears when that word is removed (shown as a diamond).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), constrained_layout=True, gridspec_kw={"width_ratios": [6, 5]})
    labels = list(toy)
    stats = [bootstrap_mean(v) for v in toy.values()]
    is_control = ["(control)" in k for k in labels]
    _bars(axes[0], [k.replace(" (control)", "") for k in labels], [s[0] for s in stats], [s[1] for s in stats], [s[2] for s in stats], [GREY if c else BLUE for c in is_control])
    axes[0].set(ylim=(0, 1), ylabel="IoU with the mask", title="Tiny model, against exact object masks")
    kinds = [k for k in ("colour", "object", "function", "shuffled", "null") if k in sd.index]
    names = {"colour": "colour word", "object": "object word", "function": 'function word "a"', "shuffled": "shuffled maps", "null": "null prompt"}
    _bars(axes[1], [names[k] for k in kinds], [sd.loc[k, "mean"] for k in kinds], [sd.loc[k, "low"] for k in kinds], [sd.loc[k, "high"] for k in kinds],
          [BLUE if k in ("colour", "object") else GREY for k in kinds])
    axes[1].set(ylim=(0, 1), title="Stable Diffusion 1.5, against colour masks")
    if removal:
        xs = [kinds.index(k) for k in removal if k in kinds]
        axes[1].scatter(xs, [removal[kinds[x]] for x in xs], marker="D", color=ORANGE, zorder=5, label="colour removed when the word is deleted")
        axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Does the word point at its pixels?  (blue: the named word, grey: controls that should fail; bars show 95% bootstrap intervals)")
    return fig


def show_word_maps(learner, pipe, store, prompt: str, seed: int = 0, max_words: int = 12):
    """Generate one image of `prompt` and draw the DAAM heat map of every distinct word on top of it (about 2 seconds)."""
    gen = Generation(dict(prompt=prompt, colours=(), objects=()), seed, generate(pipe, store, prompt, seed), store.calls)
    words = list(dict.fromkeys(prompt.replace(",", " ").split()))[:max_words]
    columns = 4
    rows = math.ceil((len(words) + 1) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 2.8), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(gen.pixels.numpy())
    axes[0, 0].set_title("picture", fontsize=9)
    for ax, word in zip(axes.flat[1:], words):
        overlay(ax, gen.pixels, daam_heatmap(learner, pipe, gen, word), f'"{word}"')
    plt.tight_layout()
    return fig


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict):
    """One panel per quiz question: the lesson's own value next to the quiz run(s)."""
    panels = [("Q1: colour-word IoU, toy", q1), ("Q2: colour-word IoU, SD", q2), ("Q3: colour-word IoU by block, SD", q3), ("Q4: colour removed with the word", q4), ("Q5: colour-word IoU, SD", q5)]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), constrained_layout=True)
    for ax, (title, values) in zip(axes, panels):
        labels = list(values)
        ax.bar(range(len(labels)), [values[k] for k in labels], color=[GREY if i == 0 and "block" not in title else BLUE for i in range(len(labels))], width=0.65)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
        ax.set(title=title, ylim=(0, 1))
        ax.title.set_fontsize(9)
        for i, k in enumerate(labels):
            ax.text(i, values[k] + 0.02, f"{values[k]:.2f}", ha="center", fontsize=8)
    return fig
