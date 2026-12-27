"""Plumbing for [13.4] Sparse Autoencoders for Diffusion Models: loading SDXL-Turbo and CLIP, drawing pictures with hooks,
and plots. The methods the lesson teaches (the hooks, the sparse autoencoder, the feature
readers and the attribute measurements) are written by the learner in the notebook, not here.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

TURBO_ID = "stabilityai/sdxl-turbo"
TURBO_REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
IMAGE_SIZE = 512
TURBO_STEPS = 4

# Example letters for the blind test in Part 4. Don't look before you've written down your own.
EXAMPLE_NOTES = """
---R-L
------
-R----
------
R-----
"""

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


def start_noise(pipe, generators: Sequence[t.Generator], size: int = IMAGE_SIZE) -> Tensor:
    """The starting noise of each picture, [n, 4, size/8, size/8] in the UNet's dtype, from the picture's own generator."""
    shape = (1, pipe.unet.config.in_channels, size // 8, size // 8)
    rows = [t.randn(shape, generator=g, dtype=t.float32) for g in generators]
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
    Each picture has its own generator, for the starting noise and for the sampler's noise at every step,
    so a picture depends on its prompt and its seed, not on the others in the batch. Returns images [n, 3, size, size] in [0, 1] on the CPU."""
    assert len(prompts) == len(seeds)
    generators = [t.Generator("cpu").manual_seed(int(seed)) for seed in seeds]
    with hooked(hooks):
        latents = pipe(
            list(prompts), height=size, width=size, num_inference_steps=steps, guidance_scale=0.0,
            latents=start_noise(pipe, generators, size), generator=generators, output_type="latent",
        ).images
    # decode with the VAE kept in fp32 (SDXL's VAE overflows in fp16), a few pictures at a time
    scale = pipe.vae.config.scaling_factor
    decoded = [pipe.vae.decode(chunk.float() / scale).sample for chunk in latents.split(4)]
    return (t.cat(decoded) / 2 + 0.5).clamp(0, 1).float().cpu()


# ---------------------------------------------------------------------------------------------------------------
# CLIP plumbing
# ---------------------------------------------------------------------------------------------------------------


_CLIP_CACHE: dict[bytes, Tensor] = {}  # we score the same pictures with many texts, so keep every feature vector


@t.inference_mode()
def clip_image_features(clip, images: Tensor, batch: int = 64) -> Tensor:
    """Unit-length CLIP image features [n, 512] for images [n, 3, H, W] in [0, 1]."""
    model, processor = clip
    pixels = [(image.permute(1, 2, 0).numpy() * 255).astype(np.uint8) for image in images]
    keys = [hashlib.md5(p.tobytes() + str(p.shape).encode()).digest() for p in pixels]
    new = list({key: p for key, p in zip(keys, pixels) if key not in _CLIP_CACHE}.items())
    for i in range(0, len(new), batch):
        chunk = new[i : i + batch]
        inputs = processor(images=[p for _, p in chunk], return_tensors="pt").to(model.device)
        features = model.get_image_features(**inputs)
        features = features if isinstance(features, Tensor) else features.pooler_output
        _CLIP_CACHE.update(zip([key for key, _ in chunk], (features / features.norm(dim=-1, keepdim=True)).float().cpu().clone()))
    return t.stack([_CLIP_CACHE[key] for key in keys])


@t.inference_mode()
def clip_text_features(clip, texts: Sequence[str]) -> Tensor:
    """Unit-length CLIP text features [n, 512]."""
    model, processor = clip
    inputs = processor(text=list(texts), return_tensors="pt", padding=True).to(model.device)
    features = model.get_text_features(**inputs)
    features = features if isinstance(features, Tensor) else features.pooler_output
    return (features / features.norm(dim=-1, keepdim=True)).float().cpu()


# ---------------------------------------------------------------------------------------------------------------
# Plots and crops
# ---------------------------------------------------------------------------------------------------------------


def to_numpy(image: Tensor, size: int = 224) -> np.ndarray:
    """[3, H, H] in [0, 1] as an array for imshow, shrunk to at most size x size (figures don't need all 512 x 512 pixels)."""
    if image.shape[-1] > size:
        image = F.interpolate(image[None].float(), size=(size, size), mode="area")[0]
    return image.permute(1, 2, 0).clamp(0, 1).numpy()


def mark_cell(image: Tensor, position: int, grid: int) -> Tensor:
    """A copy of picture `image` [3, H, H] with a red frame around the cell of a grid x grid map that `position` covers."""
    size = image.shape[-1] // grid
    row, col = divmod(int(position), grid)
    rows, cols = t.meshgrid(t.arange(image.shape[-2]), t.arange(image.shape[-1]), indexing="ij")
    distance = t.maximum((rows - (row + 0.5) * size).abs(), (cols - (col + 0.5) * size).abs())  # in pixels, from the cell's centre
    frame = (distance >= size / 2) & (distance < size / 2 + 10)
    return t.where(frame, t.tensor([1.0, 0.0, 0.0])[:, None, None], image)


def show(fig, dpi: int = 80, colours: int = 256) -> None:
    """Display a figure full of photographs as a PNG with a 256-colour palette, about a third of the usual size, and close it."""
    import io

    from IPython.display import Image, display
    from PIL import Image as PILImage

    buffer, small = io.BytesIO(), io.BytesIO()
    fig.savefig(buffer, dpi=dpi, format="png")
    plt.close(fig)
    PILImage.open(buffer).convert("RGB").quantize(colours).save(small, format="png", optimize=True)
    display(Image(small.getvalue()))


def show_images(images: Tensor | Sequence[Tensor], titles: Sequence[str] | None = None, title: str = "", per_row: int | None = None, size: float = 2.4,
                marks: Sequence[dict[str, str]] | None = None, pixels: int = 224):
    """A row (or grid) of pictures [3, H, W]. `marks` draws a coloured bar above the edited part of a picture:
    one dictionary per picture, from "left", "right" or "all" to a colour. `pixels` is the resolution a picture is shrunk to."""
    n = len(images)
    per_row = per_row or n
    rows = (n + per_row - 1) // per_row
    lines = 0 if titles is None else max(str(name).count("\n") + 1 for name in titles)
    fig, axes = plt.subplots(rows, per_row, figsize=(size * per_row, (size + 0.17 * lines + (0.08 if marks else 0)) * rows + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i in range(n):
        ax, picture = axes[i // per_row, i % per_row], to_numpy(images[i], pixels)
        ax.imshow(picture)
        width = picture.shape[1]
        for part, colour in (marks[i] if marks else {}).items():
            start, stop = {"left": (0, 0.49), "right": (0.51, 1), "all": (0, 1)}[part]
            ax.plot([start * width - 0.5, stop * width - 0.5], [-0.025 * width] * 2, color=colour, lw=2.2 * size, solid_capstyle="butt", clip_on=False)
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(picture.shape[0] - 0.5, -0.5)
        if titles is not None:
            ax.set_title(titles[i], fontsize=8, pad=5 + 2 * size if marks else 6)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def patch_gallery(rows: Sequence[Sequence[Tensor]], row_titles: Sequence[str], title: str = "", size: float = 1.5):
    """A gallery of crops: one row per feature, one crop per column."""
    n_cols = max(len(r) for r in rows)
    height = size * len(rows) * 1.22 + 0.4
    fig, axes = plt.subplots(len(rows), n_cols, figsize=(size * n_cols, height), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (crops, name) in enumerate(zip(rows, row_titles)):
        axes[i, 0].text(0, 1.06, name, transform=axes[i, 0].transAxes, fontsize=9, ha="left", va="bottom")
        for j, crop in enumerate(crops):
            axes[i, j].imshow(to_numpy(crop))
    if title:
        fig.suptitle(title)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 0.65 / height, wspace=0.05, hspace=0.22)
    return fig


def sheet_with_word(word: str, height: int = 512, width: int = 256) -> Tensor:
    """A white sheet [3, height, width] with `word` printed on it twice, once in each of its two squares."""
    from matplotlib import font_manager
    from PIL import Image as PILImage
    from PIL import ImageDraw, ImageFont

    sheet = PILImage.new("RGB", (width, height), "white")
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 84)
    for y in (height // 4, 3 * height // 4):
        ImageDraw.Draw(sheet).text((width // 2, y), word, font=font, fill="black", anchor="mm")
    return t.from_numpy(np.array(sheet)).permute(2, 0, 1).float() / 255
