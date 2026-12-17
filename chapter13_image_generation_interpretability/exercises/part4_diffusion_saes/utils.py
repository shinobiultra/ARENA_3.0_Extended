"""Plumbing for [13.4] Sparse Autoencoders for Diffusion Models: loading SDXL-Turbo and CLIP, drawing pictures with hooks,
the prompt lists, image crops and plots. The methods the lesson teaches (the hooks, the sparse autoencoder, the feature
readers and the attribute measurements) are written by the learner in the notebook, not here.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor, nn

TURBO_ID = "stabilityai/sdxl-turbo"
TURBO_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
IMAGE_SIZE = 512
TURBO_STEPS = 4

# ---------------------------------------------------------------------------------------------------------------
# Loading and generating
# ---------------------------------------------------------------------------------------------------------------


def load_turbo(device: str | t.device = "cuda"):
    """SDXL-Turbo (fp16 weights, pinned revision). Draws a 512 x 512 picture in 1 to 4 steps, with no classifier-free guidance."""
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        TURBO_ID, revision=TURBO_REVISION, torch_dtype=t.float16, variant="fp16", use_safetensors=True
    ).to(device)
    pipe.vae.to(dtype=t.float32)  # SDXL's VAE overflows in fp16; keeping it in fp32 up front stops the pipeline from casting it on every call
    pipe.set_progress_bar_config(disable=True)
    for module in (pipe.unet, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
        module.requires_grad_(False)
    return pipe


def load_clip(device: str | t.device = "cuda"):
    """CLIP ViT-B/32 and its processor, pinned, in eval mode (the CLIP of 13.3)."""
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
def generate(pipe, prompts: Sequence[str], seeds: Sequence[int], hooks: Iterable[tuple[nn.Module, Callable]] = (),
             steps: int = TURBO_STEPS, size: int = IMAGE_SIZE) -> Tensor:
    """Draw one picture per (prompt, seed) pair with `steps` steps and no guidance, with forward hooks installed.
    The UNet runs once per step on a batch of n, so a hook sees call 0, 1, 2, 3 for the four steps.
    The same prompts and seeds always give the same pictures. Returns images [n, 3, size, size] in [0, 1] on the CPU."""
    assert len(prompts) == len(seeds)
    noise = t.Generator("cpu").manual_seed(int(seeds[0]) + 1000)  # the sampler's own per-step noise
    with hooked(hooks):
        latents = pipe(
            list(prompts), height=size, width=size, num_inference_steps=steps, guidance_scale=0.0,
            latents=start_noise(pipe, seeds, size), generator=noise, output_type="latent",
        ).images
    # decode with the VAE kept in fp32 (SDXL's VAE overflows in fp16), a few pictures at a time
    scale = pipe.vae.config.scaling_factor
    decoded = [pipe.vae.decode(chunk.float() / scale).sample for chunk in latents.split(4)]
    return (t.cat(decoded) / 2 + 0.5).clamp(0, 1).float().cpu()


def generate_batched(pipe, prompts: Sequence[str], seeds: Sequence[int], hooks_for: Callable[[int], Iterable] | None = None, batch: int = 16, **kwargs) -> Tensor:
    """`generate` in chunks of `batch`. `hooks_for(n)` makes fresh hooks for a chunk of n pictures (hooks that count calls must be fresh)."""
    chunks = []
    for i in range(0, len(prompts), batch):
        p, s = prompts[i : i + batch], seeds[i : i + batch]
        chunks.append(generate(pipe, p, s, hooks=hooks_for(len(p)) if hooks_for else (), **kwargs))
    return t.cat(chunks)


# ---------------------------------------------------------------------------------------------------------------
# CLIP plumbing and the two scores of 13.3
# ---------------------------------------------------------------------------------------------------------------


@t.inference_mode()
def clip_image_features(clip, images: Tensor, batch: int = 64) -> Tensor:
    """Unit-length CLIP image features [n, 512] for images [n, 3, H, W] in [0, 1]."""
    model, processor = clip
    out = []
    for i in range(0, len(images), batch):
        chunk = images[i : i + batch]
        inputs = processor(images=[(img.permute(1, 2, 0).numpy() * 255).astype(np.uint8) for img in chunk], return_tensors="pt").to(model.device)
        features = model.get_image_features(**inputs)
        features = features if isinstance(features, Tensor) else features.pooler_output
        out.append((features / features.norm(dim=-1, keepdim=True)).float().cpu())
    return t.cat(out)


@t.inference_mode()
def clip_text_features(clip, texts: Sequence[str]) -> Tensor:
    """Unit-length CLIP text features [n, 512]."""
    model, processor = clip
    inputs = processor(text=list(texts), return_tensors="pt", padding=True).to(model.device)
    features = model.get_text_features(**inputs)
    features = features if isinstance(features, Tensor) else features.pooler_output
    return (features / features.norm(dim=-1, keepdim=True)).float().cpu()


def clip_margin(image_features: Tensor, positive: Tensor, negative: Tensor) -> Tensor:
    """100 x (cosine to the positive text - cosine to the negative text), one per image: the margin you wrote in 13.3."""
    return 100 * (image_features @ positive - image_features @ negative)


def prompt_score(image_features: Tensor, prompt_features: Tensor) -> Tensor:
    """100 x the cosine between each picture [n, d] and its own prompt [n, d]: how well a picture still matches what was asked."""
    return 100 * (image_features * prompt_features).sum(-1)


# ---------------------------------------------------------------------------------------------------------------
# Plots and crops
# ---------------------------------------------------------------------------------------------------------------


def to_numpy(image: Tensor) -> np.ndarray:
    return image.permute(1, 2, 0).clamp(0, 1).numpy()


def crop_patch(image: Tensor, position: int, grid: int, margin: float = 0.0) -> Tensor:
    """The square cell of picture `image` [3, H, W] that token `position` of a grid x grid token map covers (plus `margin` cells around it)."""
    size = image.shape[-1] // grid
    row, col = divmod(int(position), grid)
    pad = int(round(margin * size))
    y0, y1 = max(0, row * size - pad), min(image.shape[-2], (row + 1) * size + pad)
    x0, x1 = max(0, col * size - pad), min(image.shape[-1], (col + 1) * size + pad)
    return image[:, y0:y1, x0:x1]


def show_images(images: Tensor | Sequence[Tensor], titles: Sequence[str] | None = None, title: str = "", per_row: int | None = None, size: float = 2.4):
    """A row (or grid) of pictures [3, H, W]."""
    n = len(images)
    per_row = per_row or n
    rows = (n + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row, figsize=(size * per_row, size * rows + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i in range(n):
        axes[i // per_row, i % per_row].imshow(to_numpy(images[i]))
        if titles is not None:
            axes[i // per_row, i % per_row].set_title(titles[i], fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def patch_gallery(rows: Sequence[Sequence[Tensor]], row_titles: Sequence[str], title: str = "", size: float = 1.5):
    """A gallery of crops: one row per feature, one crop per column."""
    n_cols = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(size * n_cols, size * len(rows) * 1.25 + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (crops, name) in enumerate(zip(rows, row_titles)):
        axes[i, 0].text(0, 1.06, name, transform=axes[i, 0].transAxes, fontsize=9, ha="left", va="bottom")
        for j, crop in enumerate(crops):
            axes[i, j].imshow(to_numpy(crop))
    if title:
        fig.suptitle(title)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.05, hspace=0.35)
    return fig
