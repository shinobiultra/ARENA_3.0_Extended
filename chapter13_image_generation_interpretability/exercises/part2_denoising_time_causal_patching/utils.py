"""Plumbing for [13.2] Denoising-Time Causal Patching: Stable Diffusion loading, prompts and batching, the object world,
the two toy denoisers and their training, and the plots. The methods the lesson teaches (the denoising loops, switching a
word, the controls, reading a word off a picture, caching and patching) are written by the learner in the notebook, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn
from torch.nn import functional as F
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------------------------------------------
# The object world: one shape, one colour, in one of four places on a 16 x 16 canvas
# ---------------------------------------------------------------------------------------------------------------

IMAGE_SIZE = 16
N_STEPS = 8  # denoising calls of the toys
N_SHAPES, N_COLOURS, N_ROWS, N_COLUMNS = 2, 3, 2, 2
SHAPE_NAMES = ("square", "circle")
COLOUR_NAMES = ("red", "green", "blue")
COLOUR_VALUES = t.tensor([[1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])


def all_labels(device: t.device | str = "cpu") -> Tensor:
    """All 24 world states as labels [24, 4] = (shape, colour, row, column)."""
    grid = t.cartesian_prod(t.arange(N_SHAPES), t.arange(N_COLOURS), t.arange(N_ROWS), t.arange(N_COLUMNS))
    return grid.to(device)


def render_object_masks(labels: Tensor, size: int = IMAGE_SIZE) -> Tensor:
    """Boolean object masks [batch, size, size] of the shape at the label's row and column."""
    coordinates = t.arange(size, device=labels.device, dtype=t.float32)
    yy, xx = t.meshgrid(coordinates, coordinates, indexing="ij")
    centre_y = size / 4 + labels[:, 2].float() * (size / 2)
    centre_x = size / 4 + labels[:, 3].float() * (size / 2)
    dy, dx = yy[None] - centre_y[:, None, None], xx[None] - centre_x[:, None, None]
    radius = size * 0.17
    square = (dx.abs() <= radius) & (dy.abs() <= radius)
    circle = dx.square() + dy.square() <= radius**2
    return t.where(labels[:, 0, None, None] == 0, square, circle)


def render_object_world(labels: Tensor, size: int = IMAGE_SIZE) -> tuple[Tensor, Tensor]:
    """Images [batch, 3, size, size] in [-1, 1] (a coloured object on black) and their object masks."""
    masks = render_object_masks(labels, size)
    colours = COLOUR_VALUES.to(labels.device)[labels[:, 1]]
    images = t.where(masks[:, None], colours[:, :, None, None], -t.ones(labels.shape[0], 3, size, size, device=labels.device))
    return images, masks


# ---------------------------------------------------------------------------------------------------------------
# Forward noising and the sampler's schedule (written by the learner in 13.1; plumbing here)
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Schedule:
    """alpha_bars[k] is the signal kept after k noising steps; alpha_bars[0] = 1 (no noise)."""

    alpha_bars: Tensor


def make_schedule(n_steps: int = N_STEPS, beta_start: float = 0.03, beta_end: float = 0.22, device: t.device | str = "cpu") -> Schedule:
    betas = t.cat([t.zeros(1), t.linspace(beta_start, beta_end, n_steps)]).to(device)
    return Schedule(alpha_bars=t.cumprod(1 - betas, dim=0))


def q_sample(x0: Tensor, steps: Tensor, noise: Tensor, schedule: Schedule) -> Tensor:
    """The noised image x_k = sqrt(alpha_bar_k) x_0 + sqrt(1 - alpha_bar_k) noise, one step k per image."""
    a = schedule.alpha_bars[steps].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise


def timestep_embedding(steps: Tensor, width: int) -> Tensor:
    """Sinusoidal embedding of the step: [batch] -> [batch, width]."""
    half = width // 2
    frequencies = t.exp(-math.log(10_000.0) * t.arange(half, device=steps.device, dtype=t.float32) / max(half - 1, 1))
    phases = steps.float()[:, None] * frequencies[None]
    return t.cat([phases.sin(), phases.cos()], dim=-1)


@dataclass
class ActivationCache:
    """Cached activations, keyed by (denoising step, layer name). Set `step` before each call of the model."""

    values: dict[tuple[int, str], Tensor] = field(default_factory=dict)
    step: int | None = None


@dataclass(frozen=True)
class ActivationPatch:
    """Replace `channels` (all, if None) of layer `layer`'s output with `donor`'s, inside `mask`, at the model call of step `step`."""

    layer: str
    step: int
    donor: Tensor
    mask: Tensor
    channels: Tensor | None = None  # None: all channels


# ---------------------------------------------------------------------------------------------------------------
# Two denoisers that predict the clean image from a noisy one: one with a planted bottleneck, one without
# ---------------------------------------------------------------------------------------------------------------


class ResidualConvBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


def _coordinates(batch: int, height: int, width: int, device) -> Tensor:
    yy, xx = t.meshgrid(t.linspace(-1, 1, height, device=device), t.linspace(-1, 1, width, device=device), indexing="ij")
    return t.stack([yy, xx]).expand(batch, -1, -1, -1)


class PlantedDenoiser(nn.Module):
    """A denoiser whose answer is planted: an `early` block, then a `concept` site where the shape and colour label
    is written (as a vector, only inside the object's mask) into the first channels, then `middle` and `late` blocks.
    Nothing needs to be found: the concept lives at (`concept`, those channels, inside the object)."""

    layer_names = ("latent", "early", "concept", "middle", "late")

    def __init__(self, width: int = 12, concept_channels: int = 4):
        super().__init__()
        self.width, self.concept_channels = width, concept_channels
        self.input_projection = nn.Conv2d(5, width, 3, padding=1)
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.shape_embedding = nn.Embedding(N_SHAPES, concept_channels)
        self.colour_embedding = nn.Embedding(N_COLOURS, concept_channels)
        self.blocks = nn.ModuleDict(
            {"latent": nn.Identity(), "early": ResidualConvBlock(width), "concept": nn.Identity(), "middle": ResidualConvBlock(width), "late": ResidualConvBlock(width)}
        )
        self.output_projection = nn.Sequential(nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1))

    def patch_layer(self, name: str) -> nn.Module:
        return self.blocks[name]

    def concept_feature(self, labels: Tensor, size: int) -> Tensor:
        masks = render_object_masks(labels, size).float()
        vectors = self.shape_embedding(labels[:, 0]) + self.colour_embedding(labels[:, 1])
        return F.pad(vectors[:, :, None, None] * masks[:, None], (0, 0, 0, 0, 0, self.width - self.concept_channels))

    def forward(self, noisy: Tensor, steps: Tensor, labels: Tensor) -> Tensor:
        noisy = self.blocks["latent"](noisy)
        batch, _, height, width = noisy.shape
        hidden = self.input_projection(t.cat([noisy, _coordinates(batch, height, width, noisy.device)], 1))
        hidden = self.blocks["early"](hidden + self.time_projection(timestep_embedding(steps, self.width))[:, :, None, None])
        hidden = self.blocks["concept"](hidden + self.concept_feature(labels, height))
        return self.output_projection(self.blocks["late"](self.blocks["middle"](hidden)))


class FilmBlock(nn.Module):
    """A residual conv block whose scale and shift come from the label and the step (feature-wise modulation)."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.conv1, self.conv2 = nn.Conv2d(width, width, 3, padding=1), nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(width, 2 * width)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        scale, shift = self.film(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.conv1(F.silu(self.norm(x)) * (1 + scale) + shift)
        return x + self.conv2(F.silu(h))


class _Site(nn.Module):
    """A named pass-through whose output is the hidden state after one block, so a hook can read or replace it."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class UnplantedDenoiser(nn.Module):
    """A small diffusion model we train and don't plant anything in. The label and the step enter every block through
    feature-wise modulation, so nothing says where a concept should live: we have to look."""

    layer_names = ("latent", "block1", "block2", "block3", "block4")

    def __init__(self, width: int = 24):
        super().__init__()
        self.width = width
        self.input_projection = nn.Conv2d(5, width, 3, padding=1)
        self.time_projection = nn.Sequential(nn.Linear(width, width), nn.SiLU())
        self.embeddings = nn.ModuleList([nn.Embedding(n, width) for n in (N_SHAPES, N_COLOURS, N_ROWS, N_COLUMNS)])
        self.blocks = nn.ModuleList([FilmBlock(width) for _ in self.layer_names[1:]])
        self.sites = nn.ModuleDict({name: _Site() for name in self.layer_names})
        self.output_projection = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1))

    def patch_layer(self, name: str) -> nn.Module:
        return self.sites[name]

    def forward(self, noisy: Tensor, steps: Tensor, labels: Tensor) -> Tensor:
        noisy = self.sites["latent"](noisy)
        batch, _, height, width = noisy.shape
        condition = self.time_projection(timestep_embedding(steps, self.width)) + sum(e(labels[:, i]) for i, e in enumerate(self.embeddings))
        hidden = self.input_projection(t.cat([noisy, _coordinates(batch, height, width, noisy.device)], 1))
        for name, block in zip(self.layer_names[1:], self.blocks):
            hidden = self.sites[name](block(hidden, condition))
        return self.output_projection(hidden)


def train_denoiser(model: nn.Module, steps: int = 350, batch_size: int = 32, lr: float = 2e-3, seed: int = 0, device: t.device | str = "cpu", object_weight: float = 5.0, desc: str = "training") -> list[float]:
    """Train a denoiser to predict the clean image of a noised world state. Returns the loss at every step."""
    device = t.device(device)
    model.to(device).train()
    g = t.Generator(device=device).manual_seed(seed + 1)
    schedule = make_schedule(device=device)
    table = all_labels(device)
    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses = []
    for _ in tqdm(range(steps), desc=desc, leave=False):
        labels = table[t.randint(len(table), (batch_size,), generator=g, device=device)]
        clean, mask = render_object_world(labels)
        k = t.randint(1, N_STEPS + 1, (batch_size,), generator=g, device=device)
        noisy = q_sample(clean, k, t.randn(clean.shape, generator=g, device=device), schedule)
        weights = 1.0 + object_weight * mask[:, None].float()
        loss = ((model(noisy, k, labels) - clean).square() * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return losses


def toy_pairs(n: int, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    """n (clean, corrupt) world states that differ in shape, colour and place, with a fixed starting noise for each."""
    g = t.Generator().manual_seed(seed)
    table = all_labels()
    clean, corrupt = [], []
    while len(clean) < n:
        a, b = table[t.randint(len(table), (2,), generator=g)]
        if a[0] != b[0] and a[1] != b[1] and (a[2] != b[2] or a[3] != b[3]):
            clean.append(a)
            corrupt.append(b)
    noise = t.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g)
    return t.stack(clean), t.stack(corrupt), noise


def bootstrap_band(values: np.ndarray, n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over axis 0 (the cases) with a percentile bootstrap interval, resampling whole cases."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.stack([values[rng.integers(0, len(values), len(values))].mean(0) for _ in range(n_resamples)])
    return values.mean(0), np.quantile(means, alpha / 2, axis=0), np.quantile(means, 1 - alpha / 2, axis=0)


# ---------------------------------------------------------------------------------------------------------------
# Stable Diffusion 1.5: loading, prompts, running many prompts at once, decoding
# ---------------------------------------------------------------------------------------------------------------

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SD_STEPS = 20


def load_sd15(device: str | t.device = "cuda"):
    """Stable Diffusion 1.5 (fp16, pinned revision) with the DDIM scheduler."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_ID, revision=SD_REVISION, dtype=t.float16, variant="fp16", use_safetensors=True, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.to(memory_format=t.channels_last)
    return pipe


def load_clip(device: str | t.device = "cuda"):
    """CLIP ViT-B/32 and its processor, pinned, in eval mode."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval().requires_grad_(False)
    return model, CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION)


def with_article(words: str) -> str:
    return f"{'an' if words[0] in 'aeiou' else 'a'} {words}"


def make_prompt(colour: str, thing: str, place: str, style: str = "a photo of") -> str:
    """For example "a photo of a red car on a beach"."""
    return f"{style} {with_article(f'{colour} {thing}')} {place}"


class Runner:
    """Runs your `denoise` loop for many prompts at once, in batches that fit on a small card.

    `run(prompts, latents, first_step=0)` returns every state of every run as one tensor [states, n, 4, 64, 64]: entry j is
    the latent just before step `first_step + j`, and the last entry is the finished latent.
    `steps_run` counts how many denoising steps were computed (one step of one picture counts as one).
    """

    def __init__(self, pipe, denoise: Callable, batch_size: int = 8):
        self.pipe, self.denoise, self.batch_size = pipe, denoise, batch_size
        self.device, self.steps_run, self._embeds = pipe.device, 0, {}

    @t.inference_mode()
    def embed(self, prompt: str) -> tuple[Tensor, Tensor]:
        """The text embeddings of (the empty prompt, this prompt), each [1, 77, 768]."""
        if prompt not in self._embeds:
            positive, empty = self.pipe.encode_prompt(prompt=prompt, device=self.device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="")
            self._embeds[prompt] = (empty, positive)
        return self._embeds[prompt]

    def noise(self, seeds: list[int]) -> Tensor:
        """One starting noise [4, 64, 64] per seed, stacked."""
        make = lambda seed: self.pipe.prepare_latents(1, 4, 512, 512, self.pipe.unet.dtype, self.device, t.Generator(device=self.device).manual_seed(seed))
        return t.cat([make(seed) for seed in seeds])

    def run(self, prompts: list[str], latents: Tensor, first_step: int = 0, **kwargs) -> Tensor:
        assert len(prompts) == len(latents), f"{len(prompts)} prompts but {len(latents)} latents"
        parts = []
        for start in range(0, len(prompts), self.batch_size):
            pairs = [self.embed(p) for p in prompts[start : start + self.batch_size]]
            embeds = t.cat([empty for empty, _ in pairs] + [prompted for _, prompted in pairs])
            states = self.denoise(self.pipe.unet, self.pipe.scheduler, embeds, latents[start : start + self.batch_size], first_step=first_step, **kwargs)
            parts.append(t.stack(list(states)))
            self.steps_run += len(pairs) * (len(states) - 1)
        return t.cat(parts, dim=1)

    @t.inference_mode()
    def pictures(self, latents: Tensor) -> list:
        """Decode latents [n, 4, 64, 64] to n PIL pictures of 512 x 512 pixels."""
        out = []
        for start in range(0, len(latents), 2):
            decoded = self.pipe.vae.decode(latents[start : start + 2] / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
            out += self.pipe.image_processor.postprocess(decoded, output_type="pil")
        return out


def run_each_once(runner: Runner, swaps: list) -> dict[tuple[str, int], Tensor]:
    """All 20 steps for every different (prompt, seed) of these swaps: {(prompt, seed): states [21, 4, 64, 64]}."""
    keys = sorted({(prompt, s.seed) for s in swaps for prompt in (s.old_prompt, s.new_prompt, s.filler_prompt)})
    states = runner.run([prompt for prompt, _ in keys], runner.noise([seed for _, seed in keys]))
    return {key: states[:, i] for i, key in enumerate(keys)}


# ---------------------------------------------------------------------------------------------------------------
# The swaps: one word of a prompt changes, everything else stays
# ---------------------------------------------------------------------------------------------------------------

COLOURS = ("red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "brown")
THINGS = ("umbrella", "bicycle", "car", "boat", "bird", "butterfly", "teapot", "vase", "chair", "suitcase", "flower", "backpack", "guitar", "bus", "dog", "house")
NOTHING = "meaningless random noise"
FILLERS = {"colour": "nice", "thing": "object"}  # words that fill the slot without saying which colour or which thing
SCENES = (  # colour, another colour, thing, another thing, place, seed
    ("red", "blue", "umbrella", "bicycle", "on a beach", 11),
    ("green", "red", "car", "boat", "by a river", 12),
    ("yellow", "blue", "bird", "butterfly", "in a garden", 13),
    ("red", "yellow", "teapot", "vase", "on a table", 14),
    ("blue", "green", "chair", "suitcase", "in a park", 15),
    ("yellow", "red", "flower", "bird", "in a forest", 16),
    ("green", "blue", "backpack", "guitar", "on a bench", 17),
    ("red", "green", "bus", "car", "in the snow", 18),
)


@dataclass(frozen=True)
class Swap:
    """One word of a prompt is swapped. `sentences` maps every word the reader may answer to the sentence CLIP sees."""

    kind: str  # "colour" or "thing"
    scene: int
    seed: int
    old: str
    new: str
    old_prompt: str
    new_prompt: str
    filler_prompt: str
    sentences: dict[str, str] = field(hash=False)

    @property
    def name(self) -> str:
        return f"{self.old} -> {self.new}"


def sentences_for(kind: str, thing: str) -> dict[str, str]:
    """The reader's choices: ten colours of this thing, or sixteen things, and a way out for a picture of nothing."""
    choices = {c: f"a picture of {with_article(f'{c} {thing}')}" for c in COLOURS} if kind == "colour" else {x: f"a picture of {with_article(x)}" for x in THINGS}
    return {**choices, "nothing": NOTHING}


def make_swaps() -> list[Swap]:
    """Eight scenes, a colour swap and a thing swap in each, both ways round: 32 swaps."""
    swaps = []
    for i, (colour, colour2, thing, thing2, place, seed) in enumerate(SCENES):
        for old, new in ((colour, colour2), (colour2, colour)):
            prompts = [make_prompt(c, thing, place) for c in (old, new, FILLERS["colour"])]
            swaps.append(Swap("colour", i, seed, old, new, *prompts, sentences_for("colour", thing)))
        for old, new in ((thing, thing2), (thing2, thing)):
            prompts = [make_prompt(colour, x, place) for x in (old, new, FILLERS["thing"])]
            swaps.append(Swap("thing", i, seed, old, new, *prompts, sentences_for("thing", thing)))
    return swaps


# ---------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------


def show_grid(rows: list[list], row_titles: list[str] | None = None, column_titles: list[str] | None = None, title: str = "", size: float = 1.35, captions: list[list[str]] | None = None):
    """A grid of pictures. An entry that is None leaves its place empty."""
    n_columns = max(len(row) for row in rows)
    fig, axes = plt.subplots(len(rows), n_columns, figsize=(size * n_columns + 0.9, (size + (0.2 if captions else 0)) * len(rows) + 0.5), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(n_columns):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j < len(row) and row[j] is not None:
                ax.imshow(row[j].resize((256, 256)) if hasattr(row[j], "resize") else row[j])
            if i == 0 and column_titles:
                ax.set_title(column_titles[j], fontsize=8)
            if captions and captions[i][j]:
                ax.set_xlabel(captions[i][j], fontsize=7, labelpad=2)
        if row_titles:
            axes[i][0].set_ylabel(row_titles[i], fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight() if title else 1))
    plt.show()


def scene_band(values: np.ndarray, scenes: np.ndarray, n_resamples: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over swaps [swaps, ...] with a 95% bootstrap interval that resamples whole scenes (both swaps of a scene stay together)."""
    values, scenes = np.asarray(values, dtype=float), np.asarray(scenes)
    groups = np.stack([values[scenes == s].mean(0) for s in np.unique(scenes)])
    return bootstrap_band(groups, n_resamples, seed)


START_STYLES = {
    "old": ("the old word's latent", "tab:red", "o", "-"),
    "filler": ("a filler word's latent", "tab:gray", "s", "--"),
    "static": ("wiped to static", "tab:blue", "^", "-."),
}


def plot_starts(shares: dict[str, dict[str, np.ndarray]], scenes: dict[str, np.ndarray], steps: tuple[int, ...]):
    """One panel per kind of word: the share of pictures that show the NEW word, by the step at which it takes over, for the three starts.
    `shares[kind][start]` is an array [swaps, steps] of zeros and ones."""
    fig, axes = plt.subplots(1, len(shares), figsize=(5.6 * len(shares), 3.7), sharey=True, constrained_layout=True)
    for ax, (kind, arms) in zip(np.atleast_1d(axes), shares.items()):
        for start, values in arms.items():
            label, colour, marker, line = START_STYLES[start]
            mean, low, high = scene_band(values, scenes[kind])
            ax.plot(steps, mean, line, color=colour, marker=marker, label=f"start: {label}")
            ax.fill_between(steps, low, high, color=colour, alpha=0.13)
        ax.set_title(f"we swap the {kind}")
        ax.set_xlabel(f"step at which the new word takes over (of {SD_STEPS})")
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks(steps)
    np.atleast_1d(axes)[0].set_ylabel("share of pictures that show the new word")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    plt.show()


def to_image(x: Tensor) -> np.ndarray:
    return ((x.detach().cpu().permute(1, 2, 0).clamp(-1, 1) + 1) / 2).numpy()


def plot_toy_sweep(result: dict, layer_names: tuple[str, ...], title: str):
    """Heat map of mean recovery by layer and step (left) and the controls at the best place (right)."""
    recovery = result["recovery"].mean(-1).numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.2, 1]}, constrained_layout=True)
    im = a.imshow(recovery, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    a.set_xticks(range(N_STEPS), [str(k) for k in range(1, N_STEPS + 1)])
    a.set_yticks(range(len(layer_names)), layer_names)
    a.set_xlabel("denoising call (1 = last, 8 = first)")
    a.set_title(f"{title}: mean recovery")
    fig.colorbar(im, ax=a)
    names = ["target", *result["controls"]]
    values = [result["recovery"][layer_names.index(result["best"][0]), result["best"][1] - 1].numpy(), *[v.numpy() for v in result["controls"].values()]]
    means, lows, highs = zip(*[bootstrap_band(v[:, None]) for v in values])
    means, lows, highs = [float(m[0]) for m in means], [float(x[0]) for x in lows], [float(x[0]) for x in highs]
    b.barh(names, means, xerr=[np.array(means) - lows, np.array(highs) - means], color=["tab:green"] + ["tab:gray"] * (len(names) - 1))
    b.invert_yaxis()
    b.set_xlim(-0.2, 1.1)
    b.set_xlabel(f"recovery at {result['best'][0]}, call {result['best'][1]} (95% bootstrap over pairs)")
    b.set_title("target and controls")
    plt.show()
