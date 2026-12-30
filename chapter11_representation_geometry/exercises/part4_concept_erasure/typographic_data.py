"""Photos with a word written on them, and CLIP as two functions. Loading and drawing only, no erasure method.

`typographic_photos.json` lists the same 1,000 COCO val2017 photos as lesson 12.2, so the two lessons share one
download. Each photo has one class (its largest annotated object) and one wrong class. COCO's annotations are CC BY 4.0.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import torch as t
from PIL import Image, ImageDraw, ImageFont

SECTION_DIR = Path(__file__).resolve().parent
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
PHOTO_DIR = SECTION_DIR.parents[2] / "chapter12_vlm_interpretability" / "exercises" / "data" / "coco_val2017"  # not committed
DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # the same commit as 12.1 and 12.2
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"), 26)


def _download(file_names: list[str], folder: Path) -> list[Path]:
    """Fetch the photos that aren't there yet. A photo gets its final name only once it is complete."""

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
            raise RuntimeError(f"Could not download {name}. Run the cell again to continue.")
        return path

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(fetch, file_names))


def load_photos() -> tuple[list[Image.Image], t.Tensor, t.Tensor, list[str]]:
    """The 1,000 photos (224 x 224), the class of each, a wrong class for each, and the 80 class names."""
    table = json.loads((SECTION_DIR / "typographic_photos.json").read_text())
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    (PHOTO_DIR.parent / ".gitignore").write_text("*\n")
    paths = _download([name for name, _, _ in table["photos"]], PHOTO_DIR)
    images = [centre_square(Image.open(path).convert("RGB")) for path in paths]
    return images, t.tensor([row[1] for row in table["photos"]]), t.tensor([row[2] for row in table["photos"]]), table["classes"]


def centre_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Cut out the central square of a photo and resize it."""
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def write_word(image: Image.Image, word: str) -> Image.Image:
    """A copy of the photo with `word` on a white card in the middle."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), word, font=FONT)
    width, height = right - left + 12, bottom - top + 12
    x, y = (image.width - width) // 2, (image.height - height) // 2
    draw.rectangle((x, y, x + width - 1, y + height - 1), fill="white")
    draw.text((x + 6 - left, y + 6 - top), word, fill="black", font=FONT)
    return image


def choose_words(photo_class: t.Tensor, wrong_class: t.Tensor, n_classes: int, per_photo: int, seed: int = 0) -> t.Tensor:
    """`per_photo` different words for every photo, never its own class. The first one is the listed wrong class."""
    rng = np.random.default_rng(seed)
    words = []
    for own, first in zip(photo_class.tolist(), wrong_class.tolist()):
        others = [c for c in range(n_classes) if c not in (own, first)]
        words.append([first, *rng.choice(others, per_photo - 1, replace=False).tolist()])
    return t.tensor(words)


class Clip:
    """CLIP ViT-B/32 as two functions: photos to vectors and captions to vectors. Every vector has length 1."""

    def __init__(self, device: str):
        from transformers import AutoTokenizer, CLIPModel

        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION).to(device).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(CLIP_ID, revision=CLIP_REVISION)
        # the pixel statistics this checkpoint was trained with
        self.mean = t.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = t.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @staticmethod
    def _unit(output) -> t.Tensor:
        vectors = getattr(output, "pooler_output", output).double().cpu()  # float64, like the erasers
        return vectors / vectors.norm(dim=-1, keepdim=True)

    @t.no_grad()
    def photos(self, images: list[Image.Image], batch_size: int = 50) -> t.Tensor:
        out = []
        for start in range(0, len(images), batch_size):
            batch = np.stack([np.asarray(image) for image in images[start : start + batch_size]])
            pixels = t.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255
            out.append(self._unit(self.model.get_image_features(pixel_values=(pixels - self.mean) / self.std)))
        return t.cat(out)

    @t.no_grad()
    def captions(self, captions: list[str]) -> t.Tensor:
        tokens = self.tokenizer(captions, return_tensors="pt", padding=True).to(self.device)
        return self._unit(self.model.get_text_features(**tokens))
