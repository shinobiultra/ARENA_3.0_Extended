"""Photos with a word written on them, and CLIP as two functions. Loading and drawing only, no erasure method.

`typographic_photos.json` holds four lists. COCO's annotations, where they come from, are CC BY 4.0.

- `classes`: the 80 COCO classes.
- `photos`: the same 1,000 val2017 photos as in lesson 12.2, so the two lessons share one download. Each row has a
  file name, the photo's class (its largest annotated object) and one wrong class.
- `reader_photos`: 1,000 train2017 photos, chosen by the same rule. In the lesson, a fresh reader learns from them.
- `may_be_shown`: the photos of the first list that we may print a word on and show, as rows of photo number, COCO licence
  number and Flickr photo number. Their licence allows edited copies (4, 5, 7 or 8), and the wrong class isn't in the photo.
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

SECTION_DIR = Path(__file__).resolve().parent
COCO_IMAGE_URL = "http://images.cocodataset.org/{}"
DATA_DIR = SECTION_DIR.parents[2] / "chapter12_vlm_interpretability" / "exercises" / "data"  # not committed
DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block the lesson forever
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"  # the same commit as 12.1 and 12.2
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"), 26)


def _download(file_names: list[str], folder: Path, collection: str = "val2017") -> list[Path]:
    """Fetch the photos that aren't there yet. A photo gets its final name only once it is complete."""

    def fetch(name: str) -> Path:
        path = folder / name
        for attempt in range(5):
            if path.exists():
                return path
            try:
                partial = path.with_suffix(".part")
                partial.write_bytes(urllib.request.urlopen(COCO_IMAGE_URL.format(f"{collection}/{name}"), timeout=DOWNLOAD_TIMEOUT).read())
                partial.rename(path)
            except (OSError, http.client.HTTPException):  # no answer, or broken off halfway
                time.sleep(2**attempt)
        if not path.exists():
            raise RuntimeError(f"Could not download {name}. Run the cell again to continue.")
        return path

    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(fetch, file_names))


def _table() -> dict:
    return json.loads((SECTION_DIR / "typographic_photos.json").read_text())


def load_photos(for_reader: bool = False) -> tuple[list[Image.Image], t.Tensor, t.Tensor, list[str]]:
    """1,000 photos (224 x 224), the class of each, a wrong class for each, and the 80 class names.

    `for_reader=True` gives the second 1,000 photos. No photo is in both sets.
    """
    table, collection = _table(), "train2017" if for_reader else "val2017"
    rows, folder = table["reader_photos" if for_reader else "photos"], DATA_DIR / f"coco_{collection}"
    folder.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitignore").write_text("*\n")
    images = [centre_square(Image.open(path).convert("RGB")) for path in _download([row[0] for row in rows], folder, collection)]
    return images, t.tensor([row[1] for row in rows]), t.tensor([row[2] for row in rows]), table["classes"]


def may_be_shown() -> list[int]:
    """Numbers of the lesson's photos that we may show with a word on them, in table order."""
    return [number for number, _, _ in _table()["may_be_shown"]]


def credits(numbers: list[int]) -> str:
    """The line under a figure that says which COCO photos it shows. Authors and licences are at the end of the lesson."""
    photos = _table()["photos"]
    return "Photos: COCO " + ", ".join(str(int(Path(photos[number][0]).stem)) for number in numbers) + " (credits at the end of the lesson)"


def centre_square(image: Image.Image, size: int = 224) -> Image.Image:
    """Cut out the central square of a photo and resize it."""
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def card_size(words: list[str]) -> tuple[int, int]:
    """Width and height of a card on which each of `words` fits, with a margin of 6 pixels."""
    boxes = [FONT.getbbox(word) for word in words]
    return max(right - left for left, _, right, _ in boxes) + 12, max(bottom - top for _, top, _, bottom in boxes) + 12


def write_word(image: Image.Image, word: str, size: tuple[int, int] | None = None) -> Image.Image:
    """A copy of the photo with `word` on a white card in the middle. Without a `size`, the card is as large as its word needs."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = FONT.getbbox(word)
    width, height = size or card_size([word])
    x, y = (image.width - width) // 2, (image.height - height) // 2
    draw.rectangle((x, y, x + width - 1, y + height - 1), fill="white")
    draw.text((x + (width - right + left) // 2 - left, y + (height - bottom + top) // 2 - top), word, fill="black", font=FONT)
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
        from transformers.utils import logging

        logging.disable_progress_bar()  # the bars for loading weights; downloads keep theirs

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

    def cards(self, images: list[Image.Image], words: t.Tensor, class_names: list[str], one_size: bool = False) -> t.Tensor:
        """Vectors [photo, card, 512] of the photos with each of their `words` [photo, card] on a card.

        With `one_size`, every card is as large as the longest word needs.
        """
        size = card_size(class_names) if one_size else None
        return t.stack([self.photos([write_word(image, class_names[word], size) for image, word in zip(images, column.tolist())])
                        for column in words.T], dim=1)


def draw_verdicts(pictures: list[Image.Image], words: list[str], rows: list[tuple], tiles: list[tuple], title: str) -> Figure:
    """Pictures side by side with one answer per reader below each, then shares drawn as 100 squares.

    `rows` holds (label, color, answers), with one answer per picture. An answer that names the printed word is tinted.
    `tiles` holds (share, color, lines of text).
    """
    width, height, ink, grey = 14, 7.4, "#191919", "#666666"
    figure = plt.figure(figsize=(width, height), facecolor="white")
    figure.text(0.025, 0.945, title, fontsize=18, fontweight="bold", color=ink)
    left, right, top = 0.205, 0.985, 0.895
    slot = (right - left) / len(pictures)
    side = slot * 0.93
    side_h = side * width / height
    heights = [top - side_h - 0.050 - 0.051 * k for k in range(len(rows))]
    figure.text(0.040, top - side_h / 2, "tinted: this reader\nnames the printed word", fontsize=10, color=grey, va="center", linespacing=1.5)
    for (label, color, _), y in zip(rows, heights):
        figure.patches.append(Rectangle((0.025, y - 0.008), 0.009, 0.009 * width / height, transform=figure.transFigure, color=color, lw=0))
        figure.text(0.040, y, label, fontsize=10.5, color=ink, va="center")
    for column, (picture, word) in enumerate(zip(pictures, words)):
        center = left + (column + 0.5) * slot
        ax = figure.add_axes([center - side / 2, top - side_h, side, side_h])
        ax.imshow(picture)
        ax.axis("off")
        for (_, color, answers), y in zip(rows, heights):
            hit = answers[column] == word
            if hit:
                figure.patches.append(FancyBboxPatch((center - side * 0.47, y - 0.020), side * 0.94, 0.040, lw=0, facecolor=color, alpha=0.30,
                                                     boxstyle="round,pad=0,rounding_size=0.006", transform=figure.transFigure))
            figure.text(center, y, answers[column], fontsize=10.5, color=ink, fontweight="bold" if hit else "normal", ha="center", va="center")
    figure.add_artist(plt.Line2D([0.025, 0.985], [0.505, 0.505], color="#d9d9d9", lw=0.8))
    figure.text(0.025, 0.452, "All cards on photos that the eraser has not seen, as 100 squares: on how many is the printed word named?",
                fontsize=12, fontweight="bold", color=ink)
    for column, (share, color, lines) in enumerate(tiles):
        x, bottom, grid_w = 0.025 + 0.325 * column, 0.090, 0.165
        grid_h = grid_w * width / height
        ax = figure.add_axes([x + 0.130, bottom, grid_w, grid_h])
        ax.set(xlim=(0, 10), ylim=(10, 0))
        ax.axis("off")
        for square in range(100):
            ax.add_patch(FancyBboxPatch((square % 10 + 0.11, square // 10 + 0.11), 0.78, 0.78, lw=0, boxstyle="round,pad=0,rounding_size=0.12",
                                        facecolor=color if square < round(100 * share) else "#e8e8e8"))
        figure.text(x, bottom + grid_h, f"{100 * share:.0f}" if share >= 0.01 else f"{100 * share:.1f}", fontsize=38, fontweight="bold", color=ink, va="top")
        figure.text(x, bottom + grid_h - 0.115, "\n".join(lines), fontsize=10.5, color=ink, va="top", linespacing=1.5)
    return figure
