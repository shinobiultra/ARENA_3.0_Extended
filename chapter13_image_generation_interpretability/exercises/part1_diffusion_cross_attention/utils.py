"""Plumbing for [13.1] Diffusion Models and Cross-Attention Attribution: the toy scenes, the tiny UNet, Stable Diffusion
loading and capture, the loops that draw many pictures, and plots.

The methods the lesson teaches (noising, loss, samplers, cross-attention, heat maps, masks, the comparisons and their controls)
are written by you in the notebook. Where a loop in here needs one of them, it takes your function as an argument.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

# ---------------------------------------------------------------------------------------------------------------
# Toy scenes: a described object and an unmentioned distractor, with exact masks
# ---------------------------------------------------------------------------------------------------------------

COLOUR_NAMES = ("red", "green", "blue", "yellow")
SHAPE_NAMES = ("circle", "square", "triangle")
NULL_COLOUR, NULL_SHAPE = 4, 3  # the "no word" ids used for classifier-free guidance
PALETTE = t.tensor([[0.95, 0.10, 0.10], [0.10, 0.80, 0.20], [0.15, 0.25, 0.95], [0.95, 0.90, 0.10]])
IMAGE_SIZE = 32
BACKGROUND = 0.08
GREY_OBJECT = 0.55  # the unmentioned object is always this grey, so it never depends on the prompt


def _shape_mask(shape: t.Tensor, cx: t.Tensor, cy: t.Tensor, r: t.Tensor, ys: t.Tensor, xs: t.Tensor) -> t.Tensor:
    """Boolean masks [n, 32, 32] of a circle, square or upright triangle centred at (cx, cy)."""
    dx, dy, r = xs[None] - cx[:, None, None], ys[None] - cy[:, None, None], r[:, None, None]
    circle = dx**2 + dy**2 <= r**2
    square = (dx.abs() <= 0.85 * r) & (dy.abs() <= 0.85 * r)
    triangle = (dy >= -r) & (dy <= r) & (dx.abs() <= 0.5 * (dy + r))
    kind = shape[:, None, None]
    return t.where(kind == 0, circle, t.where(kind == 1, square, triangle))


def make_scenes(n: int, generator: t.Generator, device: str | t.device = "cpu"):
    """Draw n scenes, each with the object the prompt names and a grey object (the distractor, never named) on the other side of the image.

    Returns images [n, 3, 32, 32] in [-1, 1], masks [n, 2, 32, 32] (0: the named object, 1: the distractor),
    and the named object's colour and shape ids [n].
    """
    ys, xs = t.meshgrid(t.arange(IMAGE_SIZE, device=device).float(), t.arange(IMAGE_SIZE, device=device).float(), indexing="ij")
    rand = lambda *shape: t.rand(*shape, generator=generator, device=device)  # noqa: E731
    colour = t.randint(0, 4, (n,), generator=generator, device=device)
    shape = t.randint(0, 3, (n,), generator=generator, device=device)
    distractor_shape = t.randint(0, 3, (n,), generator=generator, device=device)
    named_on_left = rand(n) < 0.5

    def place(left: t.Tensor):
        cx = t.where(left, 6 + 5 * rand(n), 21 + 5 * rand(n))
        return cx, 9 + 14 * rand(n), 4 + 2.5 * rand(n)

    named = _shape_mask(shape, *place(named_on_left), ys, xs)
    other = _shape_mask(distractor_shape, *place(~named_on_left), ys, xs)
    palette = PALETTE.to(device)
    image = t.full((n, 3, IMAGE_SIZE, IMAGE_SIZE), BACKGROUND, device=device)
    image = t.where(other[:, None], t.full((n, 3, IMAGE_SIZE, IMAGE_SIZE), GREY_OBJECT, device=device), image)
    image = t.where(named[:, None], palette[colour][:, :, None, None], image)
    return image * 2 - 1, t.stack([named, other], 1), colour, shape


def palette_pixels(images: t.Tensor, colour: t.Tensor, tolerance: float = 0.35) -> t.Tensor:
    """Boolean [n, 32, 32]: pixels of generated images closest to (and within `tolerance` of) each image's named colour."""
    x = (images + 1) / 2
    distance = ((x[:, None] - PALETTE.to(x.device)[None, :, :, None, None]) ** 2).sum(2).sqrt()
    nearest = t.where(distance.min(1).values < tolerance, distance.argmin(1), t.full_like(distance[:, 0], -1, dtype=t.long))
    return nearest == colour.view(-1, 1, 1)


def solid_patch(images: t.Tensor, colour: t.Tensor, min_cells: int = 20) -> t.Tensor:
    """Boolean [n]: does each generated image have one *connected* patch of at least `min_cells` pixels in its named colour?

    The smallest object in the training scenes has 28 pixels. In random static, no patch of one colour gets anywhere near 20.
    """
    sizes = [np.bincount(ndimage.label(mask)[0].flat)[1:].max(initial=0) for mask in palette_pixels(images, colour).cpu().numpy()]
    return t.tensor(np.array(sizes) >= min_cells)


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
    fig, axes = plt.subplots(rows, columns, figsize=(columns * scale, rows * scale * (1.4 if titles else 1.15) + 0.3), squeeze=False)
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
KEPT_TOKENS = 24  # we keep the first 24 of the 77 token positions: the start token, the prompt, the end token and some padding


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
    """What the capture processors share: the attention tables they recorded, and which tokens nobody may look at.

    `calls` is a list of (layer name, denoising step, table [cells, KEPT_TOKENS]) for the picture drawn last, averaged over the heads.
    """

    def __init__(self):
        self.batch: list[list[tuple[str, int, t.Tensor]]] = [[]]  # one list of calls per picture that was drawn together
        self.step = 0
        self.active = True
        self.blocked: list[list[int]] = []  # token positions, one list per picture
        self.block_looks: Callable | None = None  # your function: (scores [heads, cells, tokens], positions) -> shares

    @property
    def calls(self) -> list[tuple[str, int, t.Tensor]]:
        return self.batch[-1]

    def layer_names(self) -> list[str]:
        return list(dict.fromkeys(name for name, _, _ in self.calls))

    def tables(self) -> list[t.Tensor]:
        """Every recorded [cells, tokens] table of the picture drawn last, over all layers and steps."""
        return [table for _, _, table in self.calls]


class CaptureProcessor:
    """A diffusers attention processor that does ordinary cross-attention, records the shares, and can block tokens."""

    def __init__(self, name: str, store: CrossAttentionStore):
        self.name, self.store = name, store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        cells, pictures = hidden_states.shape[1], hidden_states.shape[0] // 2  # the guided batch is [no prompt, prompt]
        query = attn.head_to_batch_dim(attn.to_q(hidden_states))
        key = attn.head_to_batch_dim(attn.to_k(encoder_hidden_states))
        value = attn.head_to_batch_dim(attn.to_v(encoder_hidden_states))
        shares = attn.get_attention_scores(query, key, None)  # [2 * pictures * heads, cells, 77]
        with_prompt = shares[pictures * attn.heads :].view(pictures, attn.heads, cells, -1)  # a view: writing to it changes `shares`
        for i, positions in enumerate(self.store.blocked):
            if positions:  # redo this picture's softmax with your function
                rows = slice((pictures + i) * attn.heads, (pictures + i + 1) * attn.heads)
                scores = t.bmm(query[rows].float(), key[rows].float().transpose(1, 2)) * attn.scale
                with_prompt[i] = self.store.block_looks(scores, positions).to(shares.dtype)
        if self.store.active:
            for calls, table in zip(self.store.batch, with_prompt.mean(1)[..., :KEPT_TOKENS].float().cpu()):
                calls.append((self.name, self.store.step, table))
        out = attn.batch_to_head_dim(t.bmm(shares, value))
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
    pipe.unet.set_attn_processor({
        name: CaptureProcessor(name, store) if name.endswith("attn2.processor") else AttnProcessor2_0()
        for name in pipe.unet.attn_processors
    })
    return pipe, store


@t.no_grad()
def embed(pipe, prompt: str) -> t.Tensor:
    """What the UNet gets to see of a prompt: the text encoder's output for its 77 token positions, [77, 768]."""
    ids = pipe.tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to(pipe.device))[0][0]


def generate(
    pipe, store: CrossAttentionStore, prompt: str, seed: int, capture: bool = True, blocked: list[int] | None = None,
    embedding: t.Tensor | None = None,
):
    """One 512 x 512 picture of `prompt` from a fixed seed.

    `capture` records the cross-attention of all layers and steps in `store`. `blocked` lists token positions that no cell
    may look at. `embedding` ([77, 768]) replaces the text encoder's output for the prompt.
    """
    return generate_batch(pipe, store, [dict(prompt=prompt, seed=seed, blocked=blocked, embedding=embedding)], capture)[0]


def generate_batch(pipe, store: CrossAttentionStore, jobs: list[dict], capture: bool) -> list:
    """Several pictures at once, each from its own seed. A job holds the arguments of `generate`."""
    store.batch, store.step = [[] for _ in jobs], 0
    store.active, store.blocked = capture, [list(job.get("blocked") or []) for job in jobs]

    def count_step(pipeline, i, timestep, kwargs):
        store.step = i + 1
        return kwargs

    device = "cuda" if pipe.device.type == "cuda" else "cpu"
    vectors = [embed(pipe, job["prompt"]) if job.get("embedding") is None else job["embedding"] for job in jobs]
    try:
        return pipe(
            prompt_embeds=t.stack(vectors), negative_prompt_embeds=embed(pipe, "").expand(len(jobs), -1, -1), guidance_scale=SD_GUIDANCE,
            num_inference_steps=SD_STEPS, generator=[t.Generator(device).manual_seed(job["seed"]) for job in jobs], callback_on_step_end=count_step,
        ).images
    finally:
        store.blocked = []


def token_positions(pipe, prompt: str, word: str) -> list[int]:
    """Token positions (start token = 0) of every occurrence of `word` in the prompt, as the CLIP tokenizer splits it."""
    tokens = pipe.tokenizer.tokenize(prompt)
    pieces = pipe.tokenizer.tokenize(word)
    return [
        i + 1 + k for i in range(len(tokens) - len(pieces) + 1) if tokens[i : i + len(pieces)] == pieces for k in range(len(pieces))
    ]


# ---------------------------------------------------------------------------------------------------------------
# Many pictures: the prompts, and one record per colour word
# ---------------------------------------------------------------------------------------------------------------

PROMPT_TEMPLATE = "a {c1} {o1} next to a {c2} {o2}, simple flat illustration on a white background"
SD_COLOURS = ("red", "green", "blue", "yellow")
N_TABLES = 320  # 16 cross-attention layers x 20 steps: how many tables a heat map adds up
BATCH = 4  # pictures drawn at once
MAP_SIZE = 64  # masks and heat maps are compared at 64 x 64 (the finest cross-attention resolution)


def sd_prompts() -> list[dict]:
    """Twenty two-object prompts: every ordered pair of distinct colours with a ball first (12), then eight with the cube first."""
    pairs = [(a, b) for a in SD_COLOURS for b in SD_COLOURS if a != b]
    prompts = [dict(colours=(a, b), objects=("ball", "cube")) for a, b in pairs]
    prompts += [dict(colours=(a, b), objects=("cube", "ball")) for a, b in pairs[::3] + pairs[1::3]]
    for p in prompts:
        p["prompt"] = PROMPT_TEMPLATE.format(c1=p["colours"][0], o1=p["objects"][0], c2=p["colours"][1], o2=p["objects"][1])
    return prompts


def to_pixels(image) -> t.Tensor:
    """A PIL picture as [height, width, 3] in [0, 1]."""
    return t.tensor(np.asarray(image)).float() / 255


def shrink(mask: t.Tensor, size: int = MAP_SIZE) -> t.Tensor:
    """A boolean [512, 512] mask as a boolean [size, size] mask: a cell is on if more than half of its pixels are."""
    return F.avg_pool2d(mask[None, None].float(), mask.shape[-1] // size)[0, 0] > 0.5


def colourful_places(picture: t.Tensor, size: int = MAP_SIZE) -> t.Tensor:
    """A map that reads no word: how far apart the three channels of a [512, 512, 3] picture are in each cell, [size, size]."""
    cells = F.avg_pool2d(picture.permute(2, 0, 1), picture.shape[0] // size)
    return cells.amax(0) - cells.amin(0)


@dataclass
class ColourWord:
    """One colour word of one picture. `rival` is the other colour word of the same prompt."""

    prompt: str
    seed: int
    colour: str  # the word
    noun: str  # the object it describes
    position: int  # its token position (start token = 0)
    picture: t.Tensor  # [512, 512, 3] in [0, 1]
    status: str  # what your `word_status` says about the picture
    heatmap: t.Tensor  # [64, 64], the word's map
    noun_heatmap: t.Tensor
    mask: t.Tensor  # [64, 64], the cells that have the word's colour
    rival: ColourWord | None = None

    @property
    def key(self) -> tuple[str, int, str]:
        return self.prompt, self.seed, self.colour

    def __repr__(self) -> str:
        return f"ColourWord({self.colour!r} in {self.prompt.split(',')[0]!r}, seed {self.seed}: {self.status})"


def draw_colour_words(
    pipe, store: CrossAttentionStore, specs: list[dict], seeds: tuple[int, ...], word_heatmap: Callable, colour_mask: Callable,
    word_status: Callable,
) -> list[ColourWord]:
    """Draw every (prompt, seed) pair, apply your functions, and return two linked records per picture, one for each colour word."""
    from tqdm.auto import tqdm

    words = []
    jobs = [dict(spec, seed=seed) for seed in seeds for spec in specs]
    for start in tqdm(range(0, len(jobs), BATCH), desc=f"batches of {BATCH} pictures"):
        batch = jobs[start : start + BATCH]
        for job, image, calls in zip(batch, generate_batch(pipe, store, batch, capture=True), store.batch):
            picture, tables = to_pixels(image), [table for _, _, table in calls]
            pair = []
            for colour, noun in zip(job["colours"], job["objects"]):
                position, noun_position = (token_positions(pipe, job["prompt"], w) for w in (colour, noun))
                pair.append(ColourWord(
                    job["prompt"], job["seed"], colour, noun, position[0], picture, word_status(picture, colour),
                    word_heatmap(tables, position, MAP_SIZE), word_heatmap(tables, noun_position, MAP_SIZE), shrink(colour_mask(picture, colour)),
                ))
            pair[0].rival, pair[1].rival = pair[1], pair[0]
            words += pair
    return words


def second_colour(word: ColourWord) -> str:
    """The colour that the second prompt of the contest names instead of `word.colour`: one of the two that `word.prompt` doesn't use."""
    unused = [colour for colour in SD_COLOURS if colour not in word.prompt.split()]
    return unused[word.seed % 2]


def second_prompt(word: ColourWord) -> str:
    """`word.prompt` with `second_colour(word)` in the place of `word.colour`. Both prompts have the same number of tokens."""
    text = word.prompt.split(" ")
    text[text.index(word.colour)] = second_colour(word)
    return " ".join(text)


def redraw(
    pipe, store: CrossAttentionStore, words: list[ColourWord], change: Callable, desc: str, word_heatmap: Callable | None = None
) -> dict[tuple, t.Tensor] | tuple[dict[tuple, t.Tensor], dict[tuple, t.Tensor]]:
    """Draw every word's picture again from its own seed after `change(word)`, a dict of arguments for `generate`. Keyed by `word.key`.

    With your `word_heatmap`, it also returns the new heat map of the token at the word's position, keyed in the same way.
    """
    from tqdm.auto import tqdm

    after, maps = {}, {}
    for start in tqdm(range(0, len(words), BATCH), desc=desc):
        batch = words[start : start + BATCH]
        jobs = [dict(prompt=word.prompt, seed=word.seed) | change(word) for word in batch]
        images = generate_batch(pipe, store, jobs, capture=word_heatmap is not None)
        after |= {word.key: to_pixels(image) for word, image in zip(batch, images)}
        if word_heatmap is not None:
            maps |= {word.key: word_heatmap([table for _, _, table in calls], [word.position], MAP_SIZE) for word, calls in zip(batch, store.batch)}
    return after if word_heatmap is None else (after, maps)


def bootstrap_by_prompt(frame, column: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `column` and a 95% bootstrap interval that resamples whole prompts, not rows: rows of one prompt are not independent."""
    groups = [part[column].dropna().to_numpy(dtype=float) for _, part in frame.groupby("prompt")]
    groups = [g for g in groups if len(g)]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return float(np.concatenate(groups).mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def held_out_agreement(words: list[ColourWord], changes: dict[tuple, t.Tensor], recipes: dict[str, Callable]):
    """How well do weighted sums of maps predict where a deletion changes the picture, on prompts that the weights have never seen?

    `changes[word.key]` is the change map of a word, and each recipe turns a word into a list of maps. All maps are standardised. For each prompt, the
    weights are fitted (least squares over all cells) on the words of the other prompts. One row per word, one column with correlations per recipe.
    """
    import pandas as pd

    def standard(x: t.Tensor) -> t.Tensor:
        return ((x.float() - x.float().mean()) / x.float().std().clamp_min(1e-9)).flatten()

    targets = [standard(changes[word.key]) for word in words]
    frame = pd.DataFrame([{"prompt": word.prompt, "seed": word.seed} for word in words])
    for name, recipe in recipes.items():
        inputs = [t.stack([standard(m) for m in recipe(word)], dim=1) for word in words]
        column = []
        for word, x, y in zip(words, inputs, targets):
            train = [(a, b) for w, a, b in zip(words, inputs, targets) if w.prompt != word.prompt]
            weights = t.linalg.solve(sum(a.T @ a for a, _ in train), sum(a.T @ b for a, b in train))
            column.append(float(np.corrcoef((x @ weights).numpy(), y.numpy())[0, 1]))
        frame[name] = column
    return frame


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


def overlay(ax, pixels: t.Tensor, heat: t.Tensor, title: str = "") -> None:
    """A picture with a heat map drawn over it (the map rescaled to 0-1)."""
    ax.imshow(pixels.numpy())
    h = F.interpolate(((heat - heat.min()) / (heat.max() - heat.min() + 1e-9))[None, None], size=pixels.shape[:2], mode="bilinear")[0, 0]
    ax.imshow(h.numpy(), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def show_single_maps(picture, store: CrossAttentionStore, words: dict[str, list[int]], steps: tuple[int, ...] = (1, 10, 19)):
    """The picture, and single (layer, step) attention squares of each word, before anything is averaged.

    One row per word: a 64 x 64, a 16 x 16 and the 8 x 8 layer at each of `steps`. Every square is stretched to its own range.
    """
    names = store.layer_names()
    shown = [("64 x 64 layer", names[-1]), ("16 x 16 layer", next(n for n in names if "up_blocks.1" in n)), ("8 x 8 layer", next(n for n in names if "mid" in n))]
    tables = {(name, step): a for name, step, a in store.calls}
    columns = 1 + len(shown) * len(steps)
    fig, axes = plt.subplots(len(words), columns, figsize=(1.45 * columns, 1.75 * len(words)), squeeze=False)
    for row, (word, positions) in enumerate(words.items()):
        axes[row, 0].imshow(picture)
        axes[row, 0].set_title("picture" if row == 0 else "", fontsize=8)
        axes[row, 0].set_ylabel(f'"{word}"', fontsize=10)
        for col, (step, (label, name)) in enumerate(((s, x) for s in steps for x in shown), start=1):
            table = tables[(name, step)][:, positions].sum(-1)
            side = math.isqrt(len(table))
            axes[row, col].imshow(table.reshape(side, side), cmap="inferno")
            if row == 0:
                axes[row, col].set_title(f"step {step + 1}\n{label}", fontsize=8)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    return fig


def _bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def show_word_maps(pipe, store: CrossAttentionStore, word_heatmap: Callable, prompt: str, seed: int = 0, max_words: int = 15):
    """Draw one picture of `prompt`, and lay the heat map of every distinct word over it."""
    pixels = to_pixels(generate(pipe, store, prompt, seed))
    words = list(dict.fromkeys(prompt.replace(",", " ").split()))[:max_words]
    columns = 5
    rows = math.ceil((len(words) + 1) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.3, rows * 2.5), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(pixels.numpy())
    axes[0, 0].set_title("picture", fontsize=9)
    for ax, word in zip(axes.flat[1:], words):
        overlay(ax, pixels, word_heatmap(store.tables(), token_positions(pipe, prompt, word), MAP_SIZE), f'"{word}"')
    plt.tight_layout()
    return fig


def plot_true_and_false_maps(scenes: t.Tensor, masks: t.Tensor, true_maps: t.Tensor, false_maps: t.Tensor, true_words: list[str], false_words: list[str], n: int = 7):
    """Scenes, and the maps [batch, 32, 32] of the true and the false colour word on one colour scale per scene; the last row repeats the false word's map on its own scale."""
    fig, axes = plt.subplots(4, n, figsize=(1.55 * n, 6.8), squeeze=False)
    for col in range(n):
        axes[0, col].imshow(to_image(scenes[col]))
        low = min(float(m[col].min()) for m in (true_maps, false_maps))
        high = max(float(m[col].max()) for m in (true_maps, false_maps))
        for row, (maps, words) in enumerate(((true_maps, true_words), (false_maps, false_words), (false_maps, false_words)), start=1):
            axes[row, col].imshow(maps[col].cpu(), cmap="inferno", **(dict(vmin=low, vmax=high) if row < 3 else {}))
            axes[row, col].contour(masks[col, 0].cpu().float(), levels=[0.5], colors="white", linewidths=1)
            axes[row, col].contour(masks[col, 1].cpu().float(), levels=[0.5], colors="deepskyblue", linewidths=1, linestyles="--")
            axes[row, col].set_title(f'"{words[col]}"', fontsize=9)
        for ax in axes[:, col]:
            _bare(ax)
    for ax, label in zip(axes[:, 0], ("scene", "true word", "false word", "false word,\nown scale")):
        ax.set_ylabel(label, fontsize=9)
    plt.tight_layout()
    return fig


def show_colour_words(words: list[ColourWord], columns: int = 10, noun: bool = False):
    """For each word: its picture (titled with the prompt) and, below it, the word's heat map, stretched to its own range."""
    rows = math.ceil(len(words) / columns)
    fig, axes = plt.subplots(2 * rows, columns, figsize=(columns * 1.55, rows * 3.3), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, word in enumerate(words):
        row, col = divmod(i, columns)
        first, second = word.prompt.split(",")[0].split(" next to ")
        axes[2 * row, col].imshow(word.picture.numpy())
        axes[2 * row, col].set_title(f"{first},\n{second}", fontsize=7.5)
        axes[2 * row + 1, col].imshow(word.noun_heatmap if noun else word.heatmap, cmap="inferno")
        axes[2 * row + 1, col].set_title(f'"{word.noun if noun else word.colour}"', fontsize=9)
    plt.tight_layout()
    return fig


def plot_who_knows(tokens: list[str], change: t.Tensor, title: str):
    """One bar per token: how much its embedding changed."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(range(len(tokens)), change, color=BLUE)
    ax.set_xticks(range(len(tokens)), tokens, rotation=45, ha="right", fontsize=8)
    ax.set(ylabel="1 - cosine similarity", title=title)
    plt.tight_layout()
    return fig


def show_blocked_words(words: list[ColourWord], rows: dict[str, dict[tuple, t.Tensor]]):
    """One column per word: its picture, and the pictures drawn after each intervention in `rows`, from the same noise."""
    fig, axes = plt.subplots(len(rows) + 1, len(words), figsize=(2.3 * len(words), 2.35 * (len(rows) + 1)), squeeze=False)
    for column, word in zip(axes.T, words):
        for ax, picture in zip(column, [word.picture, *(after[word.key] for after in rows.values())]):
            ax.imshow(picture)
            _bare(ax)
        column[0].set_title(f'{word.prompt.split(",")[0]}\nthe word: "{word.colour}"', fontsize=8.5)
    for ax, label in zip(axes[:, 0], ("the full prompt", *rows)):
        ax.set_ylabel(label, fontsize=9.5)
    plt.tight_layout()
    return fig


def plot_contest(
    examples: dict[str, ColourWord], second_pictures: dict[tuple, t.Tensor], mixture_1: dict[tuple, t.Tensor], own_token_maps: dict[tuple, t.Tensor], contest, losers
):
    """On top one row per example: both prompts' pictures, their mixture, and the map of the token that was exchanged. Below, the counts over all words."""
    fig = plt.figure(figsize=(11, 3.3 * len(examples) + 3.6), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.3 * len(examples), 3.6])
    for panel, (title, word) in zip(top.subfigures(len(examples), 1, squeeze=False)[:, 0], examples.items()):
        first, second = word.colour, second_colour(word)
        panel.suptitle(f"{title}: {word.prompt.split(',')[0]}", fontsize=11, fontweight="bold")
        for ax, (name, image) in zip(panel.subplots(1, 4), {
            f'all tokens: "{first}"': word.picture,
            f'all tokens: "{second}"': second_pictures[word.key],
            f'its own token: "{first}", the others: "{second}"': mixture_1[word.key],
            f'looks at that token "{first}"': own_token_maps[word.key],
        }.items()):
            ax.imshow(image, cmap="inferno")
            ax.set_title(name, fontsize=9.5)
            ax.axis("off")

    left, right = bottom.subplots(1, 2, width_ratios=[1.7, 1])
    for x, (_, part) in enumerate(contest.groupby("mixture")):
        for offset, column, shade in ((-0.19, "own token", BLUE), (0.19, "other tokens", ORANGE)):
            _bar(left, x + offset, bootstrap_by_prompt(part, column), shade, {"own token": "the colour its own token names", "other tokens": "the colour the others heard"}[column] if x == 0 else None)
    left.set_xticks([0, 1], ["mixture 1\n(own token: first colour)", "mixture 2\n(own token: second colour)"])
    left.set(ylim=(0, 1), ylabel="share of pictures with this colour", title="Whose colour is drawn?")
    left.legend(fontsize=9)
    for x, (column, shade) in enumerate((("own map", BLUE), ("other pictures", GREY))):
        _bar(right, x, bootstrap_by_prompt(losers, column), shade)
    right.set_xticks([0, 1], ["its own map", "maps from\nother pictures"])
    right.set(ylim=(0, 1), ylabel="points at the winner's colour", title="Where does the losing token's map point?")


def _bar(ax, x: float, interval: tuple[float, float, float], shade: str, label: str | None = None) -> None:
    """One bar with its 95% interval, from (mean, low, high)."""
    mean, low, high = interval
    ax.bar(x, mean, width=0.36, color=shade, label=label)
    ax.errorbar(x, mean, yerr=[[mean - low], [high - mean]], color="black", capsize=3, lw=1)


def plot_quiz_runs(panels: dict[str, dict[str, float]]):
    """One panel per quiz question: the lesson's own value (grey) next to the quiz run (blue)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 3.3), constrained_layout=True)
    for ax, (title, values) in zip(axes, panels.items()):
        ax.bar(range(len(values)), list(values.values()), color=[GREY] + [BLUE] * (len(values) - 1), width=0.65)
        ax.set_xticks(range(len(values)), list(values), rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.08)
        for i, value in enumerate(values.values()):
            ax.text(i, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)
    return fig
