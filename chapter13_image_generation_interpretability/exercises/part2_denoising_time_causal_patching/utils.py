"""Plumbing for [13.2] Denoising-Time Causal Patching: the object world, the two toy denoisers, training, Stable Diffusion
loading and prompts, and the plots. The methods the lesson teaches (caching, patching, the denoising loop, the metrics
and the sweeps) are written by the learner in the notebook, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from typing import Any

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


@dataclass
class SD15Patch:
    """One intervention in Stable Diffusion's denoising loop, applied just before the UNet call of step `step`.

    kind "latent": replace `mask`ed latent cells with `donor` (a latent [1, 4, 64, 64]), mixing in `mix` of it.
    kind "random": replace them with random values matching the donor's region (seed `seed`).
    kind "block":  from `step` on, replace the masked cells of `block`'s output at every UNet call with `donor[call]`
                   (`donor` holds that block's output at each call of the donor's run, each [2, C, h, w]).
    """

    step: int
    kind: str
    donor: Any
    mask: Tensor
    mix: float = 1.0
    seed: int = 0
    block: nn.Module | None = None


@dataclass(frozen=True)
class SD15Trajectory:
    """`latents[i]` is the latent entering UNet call i (the last one is the final latent); `timesteps` are the scheduler's."""

    latents: tuple[Tensor, ...]
    timesteps: tuple[int, ...]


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
# Stable Diffusion 1.5: loading, prompts, decoding, recording UNet blocks, and the study over ten prompt pairs
# ---------------------------------------------------------------------------------------------------------------

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SD_STEPS = 20
SD_GUIDANCE = 7.5
NEGATIVE_PROMPT = "multiple objects, repeated pattern, tiled, grid, texture, text, letters, watermark, frame, border, shadow, clutter, photo, realistic, wood"
PROMPT = "a single centered solid {colour} {shape}, plain white background, flat vector icon, minimal geometric shape"
BLOCKS = {"down": lambda unet: unet.down_blocks[1], "mid": lambda unet: unet.mid_block, "up": lambda unet: unet.up_blocks[1]}


@dataclass(frozen=True)
class Case:
    """One prompt pair and seed: the donor's concept is patched into the recipient's run. `kind` is what changes."""

    kind: str  # "colour" or "shape"
    donor: tuple[str, str]  # (colour, shape)
    recipient: tuple[str, str]
    seed: int

    @property
    def donor_prompt(self) -> str:
        return PROMPT.format(colour=self.donor[0], shape=self.donor[1])

    @property
    def recipient_prompt(self) -> str:
        return PROMPT.format(colour=self.recipient[0], shape=self.recipient[1])

    @property
    def donor_text(self) -> str:
        return f"a {self.donor[0]} {self.donor[1]} icon"

    @property
    def recipient_text(self) -> str:
        return f"a {self.recipient[0]} {self.recipient[1]} icon"

    @property
    def name(self) -> str:
        return f"{self.donor[0]} {self.donor[1]} -> {self.recipient[0]} {self.recipient[1]} (seed {self.seed})"


COLOUR_PAIRS = (  # (donor colour, recipient colour, shape)
    ("red", "blue", "square"),
    ("blue", "red", "circle"),
    ("green", "yellow", "square"),
    ("yellow", "purple", "circle"),
    ("purple", "green", "square"),
)
SHAPE_PAIRS = (  # (colour, donor shape, recipient shape)
    ("red", "star", "circle"),
    ("blue", "triangle", "circle"),
    ("purple", "star", "triangle"),
    ("red", "triangle", "star"),
    ("green", "triangle", "circle"),
)


def make_cases(seeds: tuple[int, ...] = (0, 1)) -> list[Case]:
    """Ten prompt pairs (five colour swaps, five shape swaps) times the seeds."""
    cases = []
    for seed in seeds:
        for donor, recipient, shape in COLOUR_PAIRS:
            cases.append(Case("colour", (donor, shape), (recipient, shape), seed))
        for colour, donor, recipient in SHAPE_PAIRS:
            cases.append(Case("shape", (colour, donor), (colour, recipient), seed))
    return cases


def load_sd15(device: str | t.device = "cuda"):
    """Stable Diffusion 1.5 (fp16, pinned revision) with the DDIM scheduler."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_ID, revision=SD_REVISION, dtype=t.float16, variant="fp16", use_safetensors=True, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_clip(device: str | t.device = "cuda"):
    """CLIP ViT-B/32 and its processor, pinned, in eval mode."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval().requires_grad_(False)
    return model, CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION)


def encode_prompt(pipe, prompt: str, device: str | t.device = "cuda") -> Tensor:
    """Text embeddings in the order a classifier-free-guidance batch needs: [unconditional, conditional]."""
    positive, negative = pipe.encode_prompt(prompt=prompt, device=device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt=NEGATIVE_PROMPT)
    return t.cat([negative, positive])


def initial_latents(pipe, seed: int, device: str | t.device = "cuda") -> Tensor:
    """The seed's starting noise, [1, 4, 64, 64] in fp16."""
    generator = t.Generator(device=device).manual_seed(seed)
    return pipe.prepare_latents(1, pipe.unet.config.in_channels, 512, 512, pipe.unet.dtype, device, generator)


@t.inference_mode()
def decode_latents(pipe, latents: Tensor):
    """Decode a latent to a 512 x 512 PIL image."""
    decoded = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


class BlockRecorder:
    """Context manager: record the output of UNet blocks (by name in BLOCKS) at every UNet call, in call order."""

    def __init__(self, unet, names: tuple[str, ...]):
        self.unet, self.names, self.outputs, self.handles = unet, names, {n: [] for n in names}, []

    def __enter__(self):
        for name in self.names:
            self.handles.append(
                BLOCKS[name](self.unet).register_forward_hook(
                    lambda _m, _i, out, name=name: self.outputs[name].append((out[0] if isinstance(out, tuple) else out).detach().clone())
                )
            )
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def image_tensor(image) -> Tensor:
    """A PIL image as a float tensor [3, H, W] in [0, 1]."""
    return t.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)


def pixel_recovery(donor: Tensor, recipient: Tensor, patched: Tensor, region: Tensor) -> tuple[float, float]:
    """In pixel space: how far the patched image moved from the recipient toward the donor inside `region` (0 = not at
    all, 1 = all the way), and the RMS change outside the region."""
    inside = region[None].expand_as(donor)
    donor_distance = (recipient[inside] - donor[inside]).square().mean().sqrt()
    patched_distance = (patched[inside] - donor[inside]).square().mean().sqrt()
    outside = (patched[~inside] - recipient[~inside]).square().mean().sqrt()
    return float(1 - patched_distance / donor_distance.clamp_min(1e-8)), float(outside)


@dataclass
class CaseResult:
    case: Case
    margin_gap: float  # donor margin minus recipient margin: how far apart CLIP thinks the two unpatched images are
    clip: dict[str, dict[int, float]] = field(default_factory=dict)  # kind -> step -> calibrated CLIP recovery
    pixel: dict[str, dict[int, float]] = field(default_factory=dict)  # kind -> step -> pixel recovery
    outside: dict[str, dict[int, float]] = field(default_factory=dict)  # kind -> step -> RMS change outside the region
    images: dict[str, Any] = field(default_factory=dict)  # donor, recipient and chosen patched images, when asked for


def run_sd_case(learner, pipe, clip, case: Case, plan: dict[str, tuple[int, ...]], fraction: float = 0.5, guidance: float = SD_GUIDANCE, keep: dict[tuple[str, int], str] | None = None) -> CaseResult:
    """Run one case with the learner's functions. `plan` maps a kind ("latent", "random", "wrong_region", "down",
    "mid", "up") to the steps to patch. `keep` maps (kind, step) to a name under which that patched image is kept."""
    device = pipe.device
    clip_model, processor = clip
    unet, scheduler = pipe.unet, pipe.scheduler
    start = initial_latents(pipe, case.seed, device)
    block_names = tuple(k for k in plan if k in BLOCKS)
    with BlockRecorder(unet, block_names) as recorded:
        donor = learner.run_sd15_latent_trajectory(unet, scheduler, encode_prompt(pipe, case.donor_prompt, device), start, num_inference_steps=SD_STEPS, guidance_scale=guidance)
    recipient_embeds = encode_prompt(pipe, case.recipient_prompt, device)
    recipient = learner.run_sd15_latent_trajectory(unet, scheduler, recipient_embeds, start, num_inference_steps=SD_STEPS, guidance_scale=guidance)
    mask = learner.make_center_mask(64, 64, fraction=fraction, device=device)
    shifted = mask.roll((32, 32), (0, 1))
    region = learner.make_center_mask(512, 512, fraction=fraction)
    jobs = []  # (kind, step, patch)
    for kind, steps in plan.items():
        for step in steps:
            if kind == "latent":
                patch = SD15Patch(step, "latent", donor.latents[step], mask)
            elif kind == "random":
                patch = SD15Patch(step, "random", donor.latents[step], mask, seed=1000 + case.seed)
            elif kind == "wrong_region":
                patch = SD15Patch(step, "latent", donor.latents[step], shifted)
            else:
                patch = SD15Patch(step, "block", recorded.outputs[kind], mask, block=BLOCKS[kind](unet))
            jobs.append((kind, step, patch))
    images = [decode_latents(pipe, donor.latents[-1]), decode_latents(pipe, recipient.latents[-1])]
    for kind, step, patch in jobs:
        run = learner.run_sd15_latent_trajectory(
            unet, scheduler, recipient_embeds, recipient.latents[step], num_inference_steps=SD_STEPS, guidance_scale=guidance, patch=patch, first_step=step
        )
        images.append(decode_latents(pipe, run.latents[-1]))
    margins = learner.clip_donor_margins(clip_model, processor, images, case.donor_text, case.recipient_text, device)
    donor_margin, recipient_margin = float(margins[0]), float(margins[1])
    result = CaseResult(case, donor_margin - recipient_margin)
    tensors = [image_tensor(image) for image in images]
    for (kind, step, _), margin, image, tensor in zip(jobs, margins[2:], images[2:], tensors[2:]):
        result.clip.setdefault(kind, {})[step] = float(learner.calibrated_recovery(recipient_margin, donor_margin, float(margin)))
        pixel, outside = pixel_recovery(tensors[0], tensors[1], tensor, region)
        result.pixel.setdefault(kind, {})[step], result.outside.setdefault(kind, {})[step] = pixel, outside
        if keep and (kind, step) in keep:
            result.images[keep[kind, step]] = image
    result.images.update(donor=images[0], recipient=images[1])
    return result


def curve(results: list[CaseResult], kind: str, steps: tuple[int, ...], metric: str = "clip") -> np.ndarray:
    """Recovery of `kind` at each step, one row per case: [cases, steps]."""
    return np.array([[getattr(r, metric)[kind][s] for s in steps] for r in results])


def run_wrong_time(learner, pipe, clip, case: Case, apply_step: int, donor_steps: tuple[int, ...], fraction: float = 0.5) -> tuple[float, dict[int, float]]:
    """Patch at `apply_step` with the donor's latent from each of `donor_steps`. Returns the margin gap and CLIP recovery by donor step."""
    device = pipe.device
    unet, scheduler = pipe.unet, pipe.scheduler
    start = initial_latents(pipe, case.seed, device)
    donor = learner.run_sd15_latent_trajectory(unet, scheduler, encode_prompt(pipe, case.donor_prompt, device), start, num_inference_steps=SD_STEPS)
    embeds = encode_prompt(pipe, case.recipient_prompt, device)
    recipient = learner.run_sd15_latent_trajectory(unet, scheduler, embeds, start, num_inference_steps=SD_STEPS)
    mask = learner.make_center_mask(64, 64, fraction=fraction, device=device)
    images = [decode_latents(pipe, donor.latents[-1]), decode_latents(pipe, recipient.latents[-1])]
    for j in donor_steps:
        run = learner.run_sd15_latent_trajectory(unet, scheduler, embeds, recipient.latents[apply_step], num_inference_steps=SD_STEPS, patch=SD15Patch(apply_step, "latent", donor.latents[j], mask), first_step=apply_step)
        images.append(decode_latents(pipe, run.latents[-1]))
    margins = learner.clip_donor_margins(clip[0], clip[1], images, case.donor_text, case.recipient_text, device)
    return float(margins[0] - margins[1]), {j: float(learner.calibrated_recovery(float(margins[1]), float(margins[0]), float(m))) for j, m in zip(donor_steps, margins[2:])}


# ---------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------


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


def plot_signature(planted: dict, unplanted: dict, sd: list[CaseResult], steps: tuple[int, ...], control_steps: tuple[int, ...]):
    """Recovery against denoising step: the planted toy, the unplanted model and Stable Diffusion, controls on the same axes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, result, names, title in ((axes[0], planted, PlantedDenoiser.layer_names, "planted toy"), (axes[1], unplanted, UnplantedDenoiser.layer_names, "unplanted model")):
        x = np.arange(1, N_STEPS + 1)
        for i, name in enumerate(names):
            mean, low, high = bootstrap_band(result["recovery"][i].numpy().T)
            ax.plot(x, mean, marker="o", label=name)
            ax.fill_between(x, low, high, alpha=0.2)
        layer, step = result["best"]
        for k, (name, values) in enumerate(result["controls"].items()):
            if name in ("unpatched", "pixel_copy"):
                continue
            mean, low, high = bootstrap_band(values.numpy()[:, None])
            marker = {"wrong_region": "s", "wrong_time": "^", "shuffled_donor": "D"}.get(name, "o")
            colour = {"wrong_region": "k", "wrong_time": "dimgray", "shuffled_donor": "tab:brown"}.get(name, "k")
            ax.errorbar([step + 0.12 * (k - 1.5)], mean, yerr=[mean - low, high - mean], fmt=marker, color=colour, capsize=3, label=f"control: {name}".replace("_", " "))
        ax.set_xlabel("denoising call (1 = last, 8 = first)")
        ax.set_ylabel("recovery")
        ax.set_title(f"{title} (best: {layer}, call {step})")
        ax.legend(fontsize=7)
    ax = axes[2]
    for kind, colour in (("colour", "tab:red"), ("shape", "tab:blue")):
        group = [r for r in sd if r.case.kind == kind]
        for source, style in (("latent", "-"), ("mid", "--")):
            mean, low, high = bootstrap_band(curve(group, source, steps))
            ax.plot(steps, mean, style, color=colour, marker="o", ms=3, label=f"{kind} swap, {'latent' if source == 'latent' else 'mid block, held'}")
            ax.fill_between(steps, low, high, color=colour, alpha=0.15)
    for source, colour in (("random", "gray"), ("wrong_region", "k")):
        mean, low, high = bootstrap_band(curve(sd, source, control_steps))
        ax.errorbar(control_steps, mean, yerr=[mean - low, high - mean], color=colour, ls=":", marker="s", ms=3, capsize=2, label=f"control: {source.replace('_', ' ')} (all pairs)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("denoising step index (0 = first, 19 = last)")
    ax.set_ylabel("CLIP recovery")
    ax.set_title("Stable Diffusion 1.5 (ten prompt pairs, two seeds)")
    ax.legend(fontsize=7)
    plt.show()
    return fig


def plot_similarity(similarity: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    for name, values in similarity.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", label=name)
    ax.set_xlabel("gap between steps")
    ax.set_ylabel("mean cosine similarity of the masked latent")
    ax.set_title("how fast the latent changes")
    ax.legend()
    plt.show()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict):
    """One panel per quiz question: bars for single numbers, curves (by step) for lists of 19 numbers."""
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), constrained_layout=True)
    titles = ("Q1 toy recovery at concept", "Q2 latent recovery by step", "Q3 recovery at step 3", "Q4 recovery by step", "Q5 latent recovery by step")
    for ax, data, title in zip(axes, (q1, q2, q3, q4, q5), titles):
        if all(np.ndim(v) == 0 or len(v) == 1 for v in data.values()):
            ax.bar(list(data), [float(np.ravel(v)[0]) for v in data.values()])
            ax.tick_params(axis="x", labelrotation=20)
            ax.axhline(0, color="k", lw=0.5)
        else:
            for name, values in data.items():
                ax.plot(range(1, len(values) + 1), values, marker="o", ms=3, label=name)
            ax.set_xlabel("step index")
            ax.legend(fontsize=7)
        ax.set_title(title)
        ax.set_ylabel("recovery")
    plt.show()
