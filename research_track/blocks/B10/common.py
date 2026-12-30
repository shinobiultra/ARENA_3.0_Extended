"""Plumbing shared by the five studies: figures, photos and swapping in your own functions."""

from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
out = FIGURES  # `arguments` changes it to figures/mine, which git ignores
DATA = HERE / "data"  # photos are fetched here once; git ignores the folder

# One colour per role in every figure of the block.
COLORS = {
    "main": "#1d3557",
    "changed": "#e63946",
    "control": "#8d99ae",
    "extra": "#2a9d8f",
    "warm": "#f4a261",
}


def arguments(description: str, argv: list[str] | None = None, **extra) -> argparse.Namespace:
    """Every study takes --mine (use your functions from exercises.py) and --no-figure.

    With any option set, figures go to figures/mine/, so the page keeps the ones it describes.
    """
    global out
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mine", action="store_true", help="use your versions in exercises.py")
    parser.add_argument("--no-figure", action="store_true", help="print the numbers only")
    for name, options in extra.items():
        parser.add_argument(f"--{name.replace('_', '-')}", **options)
    args = parser.parse_args(argv)
    out = FIGURES if args == parser.parse_args([]) else FIGURES / "mine"
    return args


def use_mine(module_globals: dict, names: tuple[str, ...]) -> None:
    """Replace a study's reference functions with the ones you wrote."""
    exercises = import_module("research_track.blocks.B10.exercises")
    for name in names:
        module_globals[name] = getattr(exercises, name)


def save(fig, name: str, show: bool = True) -> Path:
    """Write <name>.png and close the figure."""
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    if out != FIGURES:
        (out / ".gitignore").write_text("*\n")
    path = out / f"{name}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if show:
        print(f"Figure saved to {path.relative_to(HERE.parents[2])}")
    return path


def paired_interval(
    differences: np.ndarray, groups: np.ndarray | None = None, draws: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean paired difference with a 95% percentile bootstrap interval, resampling whole groups.

    `groups[i]` names the independent unit (scene, world, training run) that difference i came from. Without it, each
    difference counts as its own unit.
    """
    differences = np.asarray(differences, dtype=float)
    groups = np.arange(len(differences)) if groups is None else np.asarray(groups)
    _, unit = np.unique(groups, return_inverse=True)
    total = np.bincount(unit, weights=differences)
    count = np.bincount(unit)
    picks = np.random.default_rng(seed).integers(0, len(total), (draws, len(total)))
    means = total[picks].sum(1) / count[picks].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(differences.mean()), float(low), float(high)


# ---- Photos with object masks ----------------------------------------------------------------------------------------

ANNOTATIONS = {
    "repo_id": "pcuenq/coco2017-instances",
    "filename": "instances_val2017.json",
    "revision": "0d2b1478a7c692d6227612841b28512da3def874",
}
IMAGE_URL = "http://images.cocodataset.org/val2017/{}"
DOWNLOAD_TIMEOUT = 20  # seconds; without it, one dead connection would block a study forever
# We edit the photos and print some of them, so we keep only licences that allow both
# (Attribution, Attribution-ShareAlike, no known restrictions, US government work).
OPEN_LICENCES = {4, 5, 7, 8}


@dataclass(frozen=True)
class Photo:
    """A centre-cropped photo with one main object.

    `mask` marks the main object's pixels, `others` the pixels of every other annotated object. `present` holds the
    COCO categories visible anywhere in the crop.
    """

    image_id: int
    label: str
    pixels: np.ndarray  # (size, size, 3) uint8
    mask: np.ndarray  # (size, size) bool
    others: np.ndarray  # (size, size) bool
    present: frozenset[str]
    source: str


def article(name: str) -> str:
    return f"an {name}" if name[0] in "aeiou" else f"a {name}"


def annotations() -> dict:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo_type="dataset", **ANNOTATIONS)).read_text())


def class_names() -> list[str]:
    return [c["name"] for c in sorted(annotations()["categories"], key=lambda c: c["id"])]


def _fetch(name: str) -> Path:
    DATA.mkdir(exist_ok=True)
    (DATA / ".gitignore").write_text("*\n")
    path = DATA / name
    for attempt in range(4):
        if path.exists():
            return path
        try:
            partial = path.with_suffix(".part")
            with urllib.request.urlopen(IMAGE_URL.format(name), timeout=DOWNLOAD_TIMEOUT) as response:
                partial.write_bytes(response.read())
            return partial.rename(path)
        except (OSError, http.client.HTTPException):  # no answer, or broken off halfway
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {name}")


def _mask(polygons: list[list[float]], width: int, height: int, size: int) -> np.ndarray:
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (width, height), 0)
    for polygon in polygons:
        if len(polygon) >= 6:
            ImageDraw.Draw(canvas).polygon([float(v) for v in polygon], fill=255)
    return np.array(_square(canvas, size, Image.NEAREST)) > 127


def _square(image, size: int, resample):
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), resample)


def load_photos(
    size: int = 224, smallest: float = 0.08, largest: float = 0.30, per_class: int = 6
) -> list[Photo]:
    """Openly licensed COCO val2017 photos where one object clearly dominates.

    The main object covers `smallest` to `largest` of the centre crop, it is the only one of its category, and no other
    single object covers more than a third of its area. At most `per_class` photos per category, in image-id order.
    """
    from PIL import Image

    data = annotations()
    names = {c["id"]: c["name"] for c in data["categories"]}
    objects = defaultdict(list)
    for row in data["annotations"]:
        objects[row["image_id"]].append(row)

    kept, counts = [], Counter()
    for info in sorted(data["images"], key=lambda row: row["id"]):
        rows = objects[info["id"]]
        if info["license"] not in OPEN_LICENCES or not rows or any(r["iscrowd"] for r in rows):
            continue
        main = max(rows, key=lambda r: r["area"])
        label = names[main["category_id"]]
        if counts[label] >= per_class or sum(r["category_id"] == main["category_id"] for r in rows) > 1:
            continue
        mask = _mask(main["segmentation"], info["width"], info["height"], size)
        if not smallest <= mask.mean() <= largest:
            continue
        others, present, crowded = np.zeros_like(mask), {label}, False
        for row in rows:
            if row is not main:
                other = _mask(row["segmentation"], info["width"], info["height"], size)
                crowded |= other.sum() > mask.sum() / 3
                others |= other
                if other.any():
                    present.add(names[row["category_id"]])
        if crowded:
            continue
        counts[label] += 1
        kept.append((info, label, mask, others & ~mask, frozenset(present)))

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(_fetch, [info["file_name"] for info, *_ in kept]))
    return [
        Photo(
            image_id=info["id"],
            label=label,
            pixels=np.array(_square(Image.open(path).convert("RGB"), size, Image.BICUBIC)),
            mask=mask,
            others=others,
            present=present,
            source=info["flickr_url"],
        )
        for path, (info, label, mask, others, present) in zip(paths, kept, strict=True)
    ]


def credits() -> dict[int, dict[str, str]]:
    """Author, title and licence by image id, for photos whose Flickr page still shows an open licence.

    Some pages are gone and some licences changed since COCO was made. Figures only print photos listed here.
    """
    rows = json.loads((HERE / "photo_credits.json").read_text())
    return {int(image_id): row for image_id, row in rows.items()}


def credit(photo: Photo) -> str:
    row = credits()[photo.image_id]
    return f"{photo.label}: [{row['title']}]({row['page']}) by {row['author']}, {row['licence']}"
