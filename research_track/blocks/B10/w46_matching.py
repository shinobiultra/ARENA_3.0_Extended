"""W46. Hide an object from CLIP, then ask what the hole itself gives away.

python -m research_track.blocks.B10.w46_matching            # about a minute on CPU
python -m research_track.blocks.B10.w46_matching --mine     # the same study with your functions
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from research_track.blocks.B10.common import (
    COLORS,
    Photo,
    arguments,
    article,
    class_names,
    credit,
    credits,
    load_photos,
    paired_interval,
    save,
    use_mine,
)

EXERCISES = ("hide_four_ways", "strict_hits", "move_mask", "two_by_two")
CLIP = ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")


# ---- The four functions you write ------------------------------------------------------------------------------------


def hide_four_ways(pixels: np.ndarray, mask: np.ndarray) -> dict[tuple[bool, bool], np.ndarray]:
    """Hide the object four ways: with or without its outline, with or without the rest of the photo.

    pixels: (height, width, 3) uint8. mask: (height, width) bools, True on the object. Return four new uint8 pictures of
    the same size, keyed `outline, context`:

    - True, True: the photo with the object painted over in one flat colour
    - False, True: the photo with the object's bounding box painted over, in the same colour
    - True, False: the object's shape filled with black, on a white canvas
    - False, False: its bounding box filled with black, on a white canvas

    The flat colour is the mean colour (red, green and blue apart) of all pixels that aren't on the object, cut to whole
    numbers. The bounding box is the smallest upright rectangle around every True pixel, edges included.

    The study compares these pictures in pairs, so the two of a pair may differ in the outline or in the context and in
    nothing else.
    """
    box = box_of(mask)
    colour = pixels[~mask].mean(0).astype(np.uint8)
    white = np.full_like(pixels, 255)
    return {
        (True, True): paint(pixels, mask, colour),
        (False, True): paint(pixels, box, colour),
        (True, False): paint(white, mask, 0),
        (False, False): paint(white, box, 0),
    }


def strict_hits(scores: np.ndarray, truth: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Which rows of `scores` rank their true column strictly first?

    scores: (n, k) floats. truth: (n,) the correct column of each row. allowed: (n, k) bools; a column that isn't
    allowed can't beat the truth. Ignore `allowed` at the true column. A tie is a miss, and a
    row without rivals is a hit. Return (n,) bools.
    """
    rows = np.arange(len(scores))
    rivals = np.where(allowed, scores, -np.inf)
    rivals[rows, truth] = -np.inf
    return scores[rows, truth] > rivals.max(axis=1)


def move_mask(mask: np.ndarray, avoid: np.ndarray, step: int = 8) -> np.ndarray | None:
    """The same shape at the nearest free position, or None if there is no room.

    Shift `mask` by a multiple of `step` pixels down or up and another one sideways, so that all of it stays in the
    frame. (Only the shifts are multiples; the position needn't be one.) Return the moved mask, bools of the same size,
    at the shift where it covers no pixel of `avoid` and moves the least (Euclidean distance; any of them on a tie), or
    None if no shift is free. If the mask is already free, not moving is the nearest shift.
    """
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    up, down = ys.min() // step, (height - 1 - ys.max()) // step
    left, right = xs.min() // step, (width - 1 - xs.max()) // step
    shifts = [(dy * step, dx * step) for dy in range(-up, down + 1) for dx in range(-left, right + 1)]
    for dy, dx in sorted(shifts, key=lambda shift: shift[0] ** 2 + shift[1] ** 2):
        if not avoid[ys + dy, xs + dx].any():
            moved = np.zeros_like(mask)
            moved[ys + dy, xs + dx] = True
            return moved
    return None


def two_by_two(hits: dict[tuple[bool, bool], np.ndarray]) -> dict[str, np.ndarray]:
    """Per-photo effects of the outline and of the context.

    `hits[outline, context]` holds one bool per photo. Return three arrays with one number per photo: "outline"
    and "context", each averaged over the two levels of the other factor, and "interaction", which is how much more
    the outline helps when the context is there.
    """
    cell = {key: np.asarray(value, dtype=float) for key, value in hits.items()}
    outline_with, outline_without = (
        cell[True, True] - cell[False, True],
        cell[True, False] - cell[False, False],
    )
    context_with, context_without = (
        cell[True, True] - cell[True, False],
        cell[False, True] - cell[False, False],
    )
    return {
        "outline": (outline_with + outline_without) / 2,
        "context": (context_with + context_without) / 2,
        "interaction": outline_with - outline_without,
    }


# ---- Edited pictures -------------------------------------------------------------------------------------------------


def box_of(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    box = np.zeros_like(mask)
    box[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = True
    return box


def grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Widen a mask by `pixels` in every direction."""
    from PIL import Image, ImageFilter

    return np.array(Image.fromarray(mask).convert("L").filter(ImageFilter.MaxFilter(2 * pixels + 1))) > 0


def paint(pixels: np.ndarray, mask: np.ndarray, colour) -> np.ndarray:
    painted = pixels.copy()
    painted[mask] = colour
    return painted


def extra_pixels(hole: np.ndarray, others: np.ndarray, seed: int) -> np.ndarray | None:
    """Background pixels that make `hole` hide exactly as many pixels as its box, or None if there aren't enough.

    They come in 16 x 16 tiles outside the box and off every other annotated object. Whole tiles come first, in random
    order, and the last one is cut to size.
    """
    box = box_of(hole)
    free = ~(box | others)
    missing = int(box.sum() - hole.sum())
    if free.sum() < missing:
        return None
    rows, cols = np.indices(free.shape) // 16
    tile = (rows * (cols.max() + 1) + cols).ravel()
    whole = np.bincount(tile, free.ravel()) == 256
    turn = np.random.default_rng(seed).permutation(len(whole)) + len(whole) * ~whole
    pixels = np.flatnonzero(free)
    chosen = np.zeros_like(free)
    chosen.flat[pixels[turn[tile[pixels]].argsort(kind="stable")[:missing]]] = True
    return chosen


def pictures(photos: list[Photo], elsewhere: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    """One list of edited pictures per condition. Holes take the photo's own mean background colour."""
    edits = {name: [] for name in CONDITIONS}
    for photo, moved in zip(photos, elsewhere, strict=True):
        for cell, picture in hide_four_ways(photo.pixels, photo.mask).items():
            edits[CELLS[cell]].append(picture)
        colour = photo.pixels[~photo.mask].mean(0).astype(np.uint8)
        extra = extra_pixels(photo.mask, photo.others, photo.image_id)
        edits["photo"].append(photo.pixels)
        edits["same hole elsewhere"].append(paint(photo.pixels, moved, colour))
        if extra is not None:  # `main` keeps only photos with room; the sweep's wider holes don't use this edit
            edits["object-shaped hole + tiles"].append(paint(photo.pixels, photo.mask | extra, colour))
    return edits


CONDITIONS = (
    "photo",
    "same hole elsewhere",
    "object-shaped hole",
    "object-shaped hole + tiles",
    "box-shaped hole",
    "outline only",
    "box only",
)
WIDTHS = (0, 3, 8, 16)
CELLS = {
    (True, True): "object-shaped hole",
    (False, True): "box-shaped hole",
    (True, False): "outline only",
    (False, False): "box only",
}


# ---- The model -------------------------------------------------------------------------------------------------------


class Matcher:
    """CLIP's two towers, returning unit vectors."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer, CLIPModel

        self.torch = torch
        self.model = CLIPModel.from_pretrained(CLIP[0], revision=CLIP[1]).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(CLIP[0], revision=CLIP[1])
        self.scale = self.model.logit_scale.exp().item()

    def images(self, pictures: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
        with torch.inference_mode():
            x = torch.tensor(np.stack(pictures)).permute(0, 3, 1, 2) / 255
            pooled = self.model.vision_model(pixel_values=(x - mean) / std).pooler_output
            vectors = self.model.visual_projection(pooled)
        return (vectors / vectors.norm(dim=-1, keepdim=True)).numpy()

    def texts(self, captions: list[str]) -> np.ndarray:
        with self.torch.inference_mode():
            tokens = self.tokenizer(captions, return_tensors="pt", padding=True)
            vectors = self.model.text_projection(self.model.text_model(**tokens).pooler_output)
        return (vectors / vectors.norm(dim=-1, keepdim=True)).numpy()


# ---- The study -------------------------------------------------------------------------------------------------------


def score(photos: list[Photo], edits: dict, matcher: Matcher, names: list[str]) -> dict:
    """Row hits (picture picks its caption) and column hits (caption picks its picture) for every condition.

    "guess" is the best caption among the main object and everything that isn't in the photo. "level" is a picture's
    mean similarity to all captions.
    """
    truth = np.array([names.index(p.label) for p in photos])
    texts = matcher.texts([f"a photo of {article(name)}" for name in names])
    # A caption for another object that really is in the photo is not a mistake, so it isn't a rival.
    absent = np.array([[name not in p.present for name in names] for p in photos])
    vectors = {name: matcher.images(batch) for name, batch in edits.items()}
    intact = matcher.scale * vectors["photo"] @ texts.T
    results = {}
    for name, images in vectors.items():
        rows = matcher.scale * images @ texts.T
        # Column direction: caption i chooses between edited picture i and every intact photo without that object.
        columns = intact[:, truth].T.copy()
        np.fill_diagonal(columns, rows[np.arange(len(photos)), truth])
        results[name] = {
            "row": strict_hits(rows, truth, absent),
            "column": strict_hits(columns, np.arange(len(photos)), absent[:, truth].T),
            "guess": np.where(absent | (np.arange(len(names)) == truth[:, None]), rows, -np.inf).argmax(1),
            "level": rows.mean(1) / matcher.scale,
        }
    return results


def percent(values: np.ndarray) -> str:
    """Mean and 95% interval over photos, in points."""
    mean, low, high = (100 * v for v in paired_interval(values))
    return f"{mean:+6.1f}  [{low:+.1f}, {high:+.1f}]"


def look(edits: dict[str, list[np.ndarray]], names: list[str]) -> dict:
    """CLIP's three best captions for one photo and each of its edits."""
    matcher = Matcher()
    captions = matcher.texts([f"a photo of {article(name)}" for name in names])
    best = {}
    for name, (picture,) in edits.items():
        order = (matcher.images([picture]) @ captions.T)[0].argsort()[::-1][:3]
        best[name] = [names[k] for k in order]
        print(f"  {name:28s}{', '.join(best[name])}")
    return best


def main(argv: list[str] | None = None) -> dict:
    grow_help = "widen every hole by this many pixels (3 covers the rims that the annotated outlines miss)"
    look_help = "only show CLIP's three best captions for one photo of this kind, for example horse"
    args = arguments(
        __doc__.splitlines()[0],
        argv,
        grow={"type": int, "default": 3, "help": grow_help},
        look={"default": "", "metavar": "KIND", "help": look_help},
    )
    if args.mine:
        use_mine(globals(), EXERCISES)
    names = class_names()
    originals, photos, elsewhere = [], [], []
    for original in load_photos(smallest=0.05, per_class=12):
        photo = replace(original, mask=grow(original.mask, args.grow))
        room = extra_pixels(photo.mask, photo.others, photo.image_id) is not None
        if room and (moved := move_mask(photo.mask, photo.mask | photo.others)) is not None:
            originals.append(original)
            photos.append(photo)
            elsewhere.append(moved)
    print(f"{len(photos)} photos, {len({p.label for p in photos})} kinds of main object, 80 captions")

    if args.look:
        kinds = [photo.label for photo in photos]
        if args.look not in kinds:
            raise SystemExit(f"No photo of that kind. Try one of: {', '.join(sorted(set(kinds)))}")
        i = kinds.index(args.look)
        return look(pictures(photos[i : i + 1], elsewhere[i : i + 1]), names)

    matcher = Matcher()
    edits = pictures(photos, elsewhere)
    results = score(photos, edits, matcher, names)
    print(f"\n{'':28s}{'picture picks caption':>24s}{'caption picks picture':>24s}{'mean similarity to all captions':>34s}")
    for name in CONDITIONS:
        row, column = results[name]["row"], results[name]["column"]
        print(f"{name:28s}{100 * row.mean():23.1f}%{100 * column.mean():23.1f}%{results[name]['level'].mean():34.3f}")

    effects = two_by_two({key: results[name]["row"] for key, name in CELLS.items()})
    print("\nPicture picks caption, effect in points with a 95% interval over photos")
    for name, values in effects.items():
        print(f"  {name:28s}{percent(values)}")
    matched = results["object-shaped hole + tiles"]["row"].astype(float)
    print(f"  {'outline, same hidden area':28s}{percent(matched - results['box-shaped hole']['row'])}")

    print("\nWhich kinds does CLIP name from the bare outline?")
    kinds = {photo.label: [] for photo in photos}
    for photo, hit in zip(photos, results["outline only"]["row"], strict=True):
        kinds[photo.label].append(hit)
    ranked = sorted(kinds.items(), key=lambda kind: (-np.mean(kind[1]), -len(kind[1])))
    print("  " + ", ".join(f"{label} {sum(hits)}/{len(hits)}" for label, hits in ranked))

    print("\nThe same photos with wider holes")
    sweep = {}
    for pixels in WIDTHS:
        wider = [replace(photo, mask=grow(photo.mask, pixels)) for photo in originals]
        cells = {name: batch for name, batch in pictures(wider, elsewhere).items() if name in CELLS.values()}
        hits = score(wider, {"photo": edits["photo"], **cells}, matcher, names)
        sweep[pixels] = two_by_two({key: hits[name]["row"] for key, name in CELLS.items()})
        # On white there is no context that a wider hole could change.
        sweep[pixels]["outline, on white"] = sweep[pixels]["outline"] - sweep[pixels]["interaction"] / 2
        line = "   ".join(f"{name} {percent(sweep[pixels][name])}" for name in ("outline", "outline, on white", "context"))
        kept = 100 * hits["object-shaped hole"]["row"].mean()
        print(f"  +{pixels:2d} pixels   object-shaped hole {kept:.0f}% right   {line}")

    if not args.no_figure:
        draw(photos, edits, results, sweep, names)
    return {"results": results, "effects": effects, "sweep": sweep}


def draw(photos: list[Photo], edits: dict, results: dict, sweep: dict, names: list[str]) -> None:
    import matplotlib.pyplot as plt

    # The first six kinds of object, by image id, that CLIP names in the intact photo and whose author we can credit.
    shown, seen, known = [], {"person"}, credits()
    for i, photo in enumerate(photos):
        printable = photo.image_id in known and photo.label not in seen
        if results["photo"]["row"][i] and printable and len(shown) < 6:
            shown.append(i)
            seen.add(photo.label)
    print("\nPhotos shown", *(credit(photos[i]) for i in shown), sep="\n  ")
    example = next((i for i in shown if photos[i].label == "horse"), shown[0])
    names_of = [name for name in CONDITIONS if name != "object-shaped hole + tiles"]
    fig, axes = plt.subplots(1, len(names_of), figsize=(2.1 * len(names_of), 2.5), layout="constrained")
    for ax, name in zip(axes, names_of, strict=True):
        ax.imshow(edits[name][example])
        ax.set_title(name, fontsize=10)
        ax.set(xticks=[], yticks=[])
    save(fig, "w46_look")

    rows = ("photo", "same hole elsewhere", "object-shaped hole", "box-shaped hole", "outline only")
    fig, axes = plt.subplots(len(rows), len(shown), figsize=(2.1 * len(shown), 2.35 * len(rows)))
    for r, name in enumerate(rows):
        for c, i in enumerate(shown):
            hit = results[name]["row"][i]
            axes[r, c].imshow(edits[name][i])
            axes[r, c].set_title(
                f"{'✓' if hit else '✗'} {names[results[name]['guess'][i]]}",
                fontsize=10,
                color=COLORS["extra"] if hit else COLORS["changed"],
            )
            axes[r, c].set(xticks=[], yticks=[])
        rate = 100 * results[name]["row"].mean()
        axes[r, 0].set_ylabel(f"{name}\n{rate:.0f}% right (all photos)", fontsize=9)
    fig.suptitle("What CLIP calls each picture", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "w46_holes")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4))
    for outline, colour, label in (
        (True, COLORS["main"], "hole shaped like the object"),
        (False, COLORS["warm"], "box-shaped hole"),
    ):
        cells = [results[CELLS[outline, context]]["row"].astype(float) for context in (False, True)]
        interval(left, [0, 1], cells, colour, label)
    left.axhline(100 * results["photo"]["row"].mean(), color=COLORS["control"], ls="--", label="intact photo")
    left.set_xticks([0, 1], ["black shape on white", "hole in its own photo"])
    left.set(xlim=(-0.3, 1.3), ylim=(-3, 100), ylabel="named correctly (%)")
    left.set_title("The object is hidden in every coloured point", fontsize=11)
    left.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.76))
    for name, colour in (("context", COLORS["extra"]), ("outline", COLORS["main"])):
        interval(right, list(sweep), [sweep[pixels][name] for pixels in sweep], colour, f"what the {name} adds")
    right.axhline(0, color="black", lw=0.8)
    right.set(xlabel="hole widened by (pixels of 224)", ylabel="points gained")
    right.set_title("Widen the hole and the outline's help fades", fontsize=11)
    right.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "w46_outline")


def interval(ax, x: list, samples: list[np.ndarray], colour: str, label: str) -> None:
    stats = 100 * np.array([paired_interval(sample) for sample in samples])
    error = np.abs(stats[:, 1:] - stats[:, :1]).T
    ax.errorbar(x, stats[:, 0], yerr=error, marker="o", lw=2, capsize=4, color=colour, label=label)


if __name__ == "__main__":
    main()
