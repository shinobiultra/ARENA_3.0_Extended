"""Plumbing for [13.3] Concept Directions and Diffusion LoRA: loading Stable Diffusion 1.5 and CLIP, generating images
with hooks, the LoRA wrapper (the one you built in 15.1), the prompts, and the plots. The methods the lesson teaches
(directions, the slider and erasure losses, the training loop, the SVD, the metrics) are written by the learner in the
notebook, not here.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn
from tqdm.auto import tqdm

SD_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SD_STEPS = 20
SD_GUIDANCE = 7.5
IMAGE_SIZE = 512

# ---------------------------------------------------------------------------------------------------------------
# Loading and generating
# ---------------------------------------------------------------------------------------------------------------


def load_sd15(device: str | t.device = "cuda"):
    """Stable Diffusion 1.5 (fp16, pinned revision) with the DDIM scheduler; no weight needs a gradient."""
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_ID, revision=SD_REVISION, dtype=t.float16, variant="fp16", use_safetensors=True, safety_checker=None, requires_safety_checker=False
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    for module in (pipe.unet, pipe.vae, pipe.text_encoder):
        module.requires_grad_(False)
    return pipe


def load_clip(device: str | t.device = "cuda"):
    """CLIP ViT-B/32 and its processor, pinned, in eval mode."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval().requires_grad_(False)
    return model, CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION)


def start_noise(pipe, seeds: Sequence[int], size: int = IMAGE_SIZE) -> Tensor:
    """The starting noise of each seed, [n, 4, size/8, size/8] in the UNet's dtype."""
    shape = (1, pipe.unet.config.in_channels, size // 8, size // 8)
    rows = [t.randn(shape, generator=t.Generator("cpu").manual_seed(int(seed)), dtype=t.float32) for seed in seeds]
    return t.cat(rows).to(pipe.device, pipe.unet.dtype)


@contextmanager
def hooked(modules_and_hooks: Iterable[tuple[nn.Module, Callable]]):
    """Register forward hooks on modules for the duration of a `with` block."""
    handles = [module.register_forward_hook(hook) for module, hook in modules_and_hooks]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@t.inference_mode()
def generate(pipe, prompts: Sequence[str], seeds: Sequence[int], hooks: Iterable[tuple[nn.Module, Callable]] = (), size: int = IMAGE_SIZE,
             steps: int = SD_STEPS, guidance: float = SD_GUIDANCE, output: str = "pt") -> Tensor:
    """Draw one image per (prompt, seed) pair with 20 DDIM steps and classifier-free guidance, with forward hooks installed.
    The UNet runs once per step on a batch of 2n: the first n rows are the unconditional passes and the last n the prompts'.
    Returns images [n, 3, size, size] in [0, 1] on the CPU (float32), or the final latents when output="latent"."""
    assert len(prompts) == len(seeds)
    with hooked(hooks):
        out = pipe(
            list(prompts), height=size, width=size, num_inference_steps=steps, guidance_scale=guidance,
            latents=start_noise(pipe, seeds, size), output_type="latent" if output == "latent" else "pt",
        ).images
    return out.float().cpu() if output != "latent" else out


def generate_batched(pipe, prompts: Sequence[str], seeds: Sequence[int], hooks_for: Callable[[int], Iterable] | None = None, batch: int = 8, **kwargs) -> Tensor:
    """`generate` in chunks of `batch` (so memory stays small). `hooks_for(n)` makes fresh hooks for a chunk of n images."""
    chunks = []
    for i in range(0, len(prompts), batch):
        p, s = prompts[i : i + batch], seeds[i : i + batch]
        chunks.append(generate(pipe, p, s, hooks=hooks_for(len(p)) if hooks_for else (), **kwargs))
    return t.cat(chunks)


def add_noise(x0: Tensor, noise: Tensor, timesteps: Tensor, alphas_cumprod: Tensor) -> Tensor:
    """The forward process of 13.1: x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) noise, for a batch of latents and timesteps."""
    a = alphas_cumprod.to(x0.device)[timesteps.to(x0.device)].view(-1, 1, 1, 1).to(x0.dtype)
    return a.sqrt() * x0 + (1 - a).sqrt() * noise.to(x0)


# ---------------------------------------------------------------------------------------------------------------
# CLIP plumbing
# ---------------------------------------------------------------------------------------------------------------


@t.inference_mode()
def clip_image_features(clip, images: Tensor) -> Tensor:
    """Unit-length CLIP image features [n, 512] for images [n, 3, H, W] in [0, 1]."""
    model, processor = clip
    inputs = processor(images=[(img.permute(1, 2, 0).numpy() * 255).astype(np.uint8) for img in images], return_tensors="pt").to(model.device)
    features = model.get_image_features(**inputs)
    features = features if isinstance(features, Tensor) else features.pooler_output
    return (features / features.norm(dim=-1, keepdim=True)).float().cpu()


@t.inference_mode()
def clip_text_features(clip, texts: Sequence[str]) -> Tensor:
    """Unit-length CLIP text features [n, 512]."""
    model, processor = clip
    inputs = processor(text=list(texts), return_tensors="pt", padding=True).to(model.device)
    features = model.get_text_features(**inputs)
    features = features if isinstance(features, Tensor) else features.pooler_output
    return (features / features.norm(dim=-1, keepdim=True)).float().cpu()


# ---------------------------------------------------------------------------------------------------------------
# LoRA on the UNet's attention layers (the adapter of 15.1)
# ---------------------------------------------------------------------------------------------------------------

ATTENTION_LAYERS = ("to_q", "to_k", "to_v", "to_out.0")


class LoRALinear(nn.Module):
    """y = W x + scale * B (A x): a frozen linear layer plus a rank-r update. B starts at zero, so the adapter starts as a no-op.
    `scale` is the dial: 0 is the original model, 1 the trained update, 2 twice that, -1 its negative."""

    def __init__(self, base: nn.Linear, rank: int, generator: t.Generator):
        super().__init__()
        self.base, self.rank, self.scale = base, rank, 1.0
        device = base.weight.device
        self.A = nn.Parameter((t.randn(rank, base.in_features, generator=generator) / math.sqrt(base.in_features)).to(device))
        self.B = nn.Parameter(t.zeros(base.out_features, rank, device=device))

    def forward(self, x: Tensor) -> Tensor:
        if self.scale == 0:
            return self.base(x)
        update = (x.to(self.A.dtype) @ self.A.T) @ self.B.T
        return self.base(x) + (self.scale * update).to(x.dtype)


def inject_lora(unet, rank: int = 4, seed: int = 0) -> dict[str, LoRALinear]:
    """Wrap every attention projection (to_q, to_k, to_v, to_out) of every attention block of the UNet in a LoRALinear.
    Returns {layer name: LoRALinear}: this dict is what the lesson calls `lora`. Calling it twice stacks adapters, so call it once."""
    generator = t.Generator("cpu").manual_seed(seed)
    lora: dict[str, LoRALinear] = {}
    for block_name, block in list(unet.named_modules()):
        if not (block_name.endswith("attn1") or block_name.endswith("attn2")):
            continue
        for layer in ATTENTION_LAYERS:
            parent_name, _, leaf = layer.rpartition(".")
            parent = block.get_submodule(parent_name) if parent_name else block
            wrapped = LoRALinear(getattr(parent, leaf) if not parent_name else parent[int(leaf)], rank, generator)
            if parent_name:
                parent[int(leaf)] = wrapped
            else:
                setattr(parent, leaf, wrapped)
            lora[f"{block_name}.{layer}"] = wrapped
    for p in unet.parameters():
        p.requires_grad_(False)
    for module in lora.values():
        module.A.requires_grad_(True)
        module.B.requires_grad_(True)
    return lora


def lora_parameters(lora: dict[str, LoRALinear]) -> list[nn.Parameter]:
    return [p for module in lora.values() for p in (module.A, module.B)]


def lora_state(lora: dict[str, LoRALinear]) -> dict[str, tuple[Tensor, Tensor]]:
    """A detached copy of every layer's factors {name: (B, A)}, on the CPU."""
    return {name: (module.B.detach().cpu().clone(), module.A.detach().cpu().clone()) for name, module in lora.items()}


@t.no_grad()
def load_lora_state(lora: dict[str, LoRALinear], state: dict[str, tuple[Tensor, Tensor]]) -> None:
    """Install saved factors {name: (B, A)}. The rank of the saved factors may be smaller than the adapter's: the rest is zero."""
    for name, module in lora.items():
        B, A = state[name]
        module.B.zero_()
        module.A.zero_()
        module.B[:, : B.shape[1]] = B.to(module.B)
        module.A[: A.shape[0]] = A.to(module.A)


def reset_lora(lora: dict[str, LoRALinear], seed: int = 0) -> None:
    """Start a new adapter: fresh random A, B = 0, scale 1."""
    generator = t.Generator("cpu").manual_seed(seed)
    with t.no_grad():
        for module in lora.values():
            module.A.copy_((t.randn(module.A.shape, generator=generator) / math.sqrt(module.A.shape[1])).to(module.A))
            module.B.zero_()
            module.scale = 1.0


# ---------------------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------------------


def to_hwc(image: Tensor, size: int | None = None) -> np.ndarray:
    """[3, H, W] in [0, 1] as an [H, W, 3] array, optionally shrunk to `size` pixels for display."""
    if size is not None and image.shape[-1] != size:
        image = t.nn.functional.interpolate(image[None].float(), size=(size, size), mode="area")[0]
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def show_images(images: Tensor, titles: Sequence[str], columns: int | None = None, size: int = 160, title: str = ""):
    """A row (or grid) of images with a title above each."""
    columns = columns or len(images)
    rows = math.ceil(len(images) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.1, rows * 2.4), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, name in zip(axes.ravel(), images, titles):
        ax.imshow(to_hwc(image, size))
        ax.set_title(name, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


CURVE_STYLE = {
    "winter slider": ("#1f77b4", "-", "o"),
    "h-space direction": ("#ff7f0e", "-", "s"),
    "top singular direction only": ("#2ca02c", "-", "^"),
    "random adapter, same norm": ("#7f7f7f", "--", "x"),
    "swapped-prompt slider": ("#d62728", "--", "v"),
}


def plot_dials(images: dict[float, Tensor], scales: Sequence[float], scene_names: Sequence[str], curves: dict[str, tuple[list[float], list[float]]]):
    """The signature figure: the slider's picture grid (rows: scenes, columns: dial settings), then CLIP winter margin against the
    dial and the RMS pixel change from the scale-0 picture, for every candidate dial in `curves` ({name: (margins, changes)})."""
    fig = plt.figure(figsize=(12, 11.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[3, 1.35], hspace=0.16)
    grid = outer[0].subgridspec(3, len(scales), hspace=0.08, wspace=0.04)
    for row, name in enumerate(scene_names):
        for column, scale in enumerate(scales):
            ax = fig.add_subplot(grid[row, column])
            ax.imshow(to_hwc(images[scale][row], 200))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"slider scale {scale:+g}", fontsize=10)
            if column == 0:
                ax.set_ylabel(name, fontsize=8)
    bottom = outer[1].subgridspec(1, 2, wspace=0.28)
    ax_margin, ax_change = fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1])
    for name, (margins, changes) in curves.items():
        colour, line, marker = CURVE_STYLE[name]
        ax_margin.plot(scales, margins, color=colour, ls=line, marker=marker, label=name)
        ax_change.plot(scales, changes, color=colour, ls=line, marker=marker, label=name)
    ax_margin.set_xlabel("dial setting (scale)")
    ax_margin.set_ylabel("CLIP winter margin (mean of 6 pictures)")
    ax_margin.set_title("Does the dial move the picture towards winter?", fontsize=10)
    ax_margin.axhline(0, color="k", lw=0.5)
    ax_change.set_xlabel("dial setting (scale)")
    ax_change.set_ylabel("RMS pixel change from scale 0")
    ax_change.set_title("How much of the picture changes?", fontsize=10)
    handles, labels = ax_margin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.08)
    fig.suptitle("Dials on a diffusion model: five ways to turn a picture towards winter", fontsize=12)
    return fig


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict):
    """One panel per quiz question. q1: {"scales": [...], "margins": [...], "half": value}; q2, q3, q5: {label: value};
    q4: {label: (adapter off, erasure on)}."""
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.9))

    def bars(ax, data: dict, title: str, ylabel: str, colour: str = "#1f77b4"):
        ax.bar(range(len(data)), list(data.values()), color=colour)
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels(list(data), rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="k", lw=0.5)

    axes[0].plot(q1["scales"], q1["margins"], "o-", color="#1f77b4", label="Part 2 scales")
    axes[0].plot([0.5], [q1["half"]], "r*", ms=14, label="Q1: scale +0.5")
    axes[0].set_xlabel("slider scale")
    axes[0].set_ylabel("CLIP winter margin")
    axes[0].set_title("Q1: a half-way dial", fontsize=9)
    axes[0].legend(fontsize=7)
    bars(axes[1], q2, "Q2: share kept by direction 1", "share of the slider's effect", "#2ca02c")
    bars(axes[2], q3, "Q3: background change", "RMS pixel change outside the mask", "#ff7f0e")
    width = 0.38
    axes[3].bar(np.arange(len(q4)) - width / 2, [v[0] for v in q4.values()], width, label="adapter off", color="#7f7f7f")
    axes[3].bar(np.arange(len(q4)) + width / 2, [v[1] for v in q4.values()], width, label="erasure on", color="#d62728")
    axes[3].set_xticks(range(len(q4)))
    axes[3].set_xticklabels(list(q4), fontsize=8)
    axes[3].set_ylabel("CLIP detection rate")
    axes[3].set_title("Q4: dog erased, other concepts", fontsize=9)
    axes[3].legend(fontsize=7)
    bars(axes[4], q5, "Q5: colour shift (scale 4 unless a real prompt)", "mean redness change in the mask", "#9467bd")
    fig.tight_layout()
    return fig
