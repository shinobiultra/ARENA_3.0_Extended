"""W47. Read image patches as words, then check that the words belong to the patch.

python -m research_track.blocks.B10.w47_neighbors             # 3 to 5 minutes on a GPU with 12 GB
python -m research_track.blocks.B10.w47_neighbors --mine      # the same study with your functions
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from research_track.blocks.B10.common import (
    COLORS,
    Photo,
    arguments,
    credit,
    credits,
    load_photos,
    paired_interval,
    save,
    use_mine,
)
from research_track.blocks.B10.w46_matching import box_of, extra_pixels, grow, move_mask, paint

EXERCISES = ("coverage", "words_in_context", "nearest_words", "local_advantage")
CAPTIONS = {
    "repo_id": "yerevann/coco-karpathy",
    "filename": "data/test-00000-of-00001.parquet",
    "revision": "448fdb1bc7b2d09e46881c4541a14d796a3d41e8",
}
SIZE = 448  # 14 x 14 image tokens of 32 pixels each
QUERY_LAYERS = (0, 4, 8, 12, 16, 20, 24)
BANK_LAYERS = (4, 8, 12, 16, 20, 24)

# Words that name each kind of object. Plurals are added below.
NAMES = {
    "airplane": "airplane plane jet airliner aircraft",
    "baseball glove": "glove mitt",
    "bicycle": "bicycle bike",
    "boat": "boat ship sailboat",
    "cell phone": "phone cellphone",
    "cow": "cow bull calf",
    "couch": "couch sofa",
    "dining table": "table",
    "dog": "dog puppy",
    "cat": "cat kitten",
    "fire hydrant": "hydrant",
    "horse": "horse pony",
    "hot dog": "hotdog dog",
    "laptop": "laptop computer",
    "motorcycle": "motorcycle motorbike bike",
    "oven": "oven stove",
    "parking meter": "meter",
    "person": "person man woman boy girl child kid lady guy player surfer skier skateboarder snowboarder batter rider",
    "potted plant": "plant",
    "refrigerator": "refrigerator fridge",
    "sheep": "sheep lamb",
    "sports ball": "ball",
    "stop sign": "sign",
    "teddy bear": "teddy bear",
    "tennis racket": "racket racquet",
    "traffic light": "light",
    "train": "train locomotive engine",
    "tv": "tv television",
    "wine glass": "glass",
}
IRREGULAR = {"person": "people men women children"}


def names_for(label: str) -> set[str]:
    words = NAMES.get(label, label.split()[-1]).split()
    plurals = (w + ("es" if w.endswith(("s", "x", "ch", "sh")) else "s") for w in words)
    return {*words, *plurals, *IRREGULAR.get(label, "").split()}


# ---- The four functions you write ------------------------------------------------------------------------------------


def coverage(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Which share of each image token's tile does the object fill?

    mask: (height, width) bools; height is a multiple of `rows` and width of `cols`, and a tile needn't be
    square. Return (rows * cols,) floats in the order of the image tokens: left to right, then top to bottom.
    """
    height, width = mask.shape
    squares = mask.reshape(rows, height // rows, cols, width // cols)
    return squares.mean(axis=(1, 3)).reshape(-1)


def words_in_context(states, offsets, captions: list[str]) -> tuple:
    """Turn captions the model has read into dictionary entries: one vector for every word, in its own sentence.

    states: (n, tokens, width), one layer's vector at every token, in half precision and perhaps on the GPU.
    offsets: (n, tokens, 2) integers. With start, end = offsets[i, t], token t of caption i spells
        captions[i][start:end]. A token often includes the space before its word. Padding has offsets (0, 0).
    captions: n strings.

    A word is an unbroken run of the letters A-Z and a-z. Long words take several tokens, and the model reads from left
    to right, so a word's vector is the state at its last token, the only one that has read all of it. Skip a word if
    no token ends exactly where it ends: " café" is a single token, so there is nothing to store for "caf".

    Returns (vectors, words, sources) with one entry per word, caption by caption and from left to right.
    vectors: (entries, width), scaled to length 1. Convert to float32 before you scale, or close words will tie later.
    words: the words in lower case. sources: the caption (the string) each word was read in.
    Keep repeats: "glass" in a window and "glass" full of wine are two entries. That is the point of this dictionary.
    """
    import torch

    ends = offsets[..., 1]
    rows, columns, words = [], [], []
    for r, caption in enumerate(captions):
        for match in re.finditer(r"[A-Za-z]+", caption):
            hits = torch.nonzero(ends[r] == match.end()).flatten()
            if len(hits):
                rows.append(r)
                columns.append(int(hits[-1]))
                words.append(match.group().lower())
    # Full precision: rounded similarities would tie, and a tie picks a word by its place in the list.
    vectors = torch.nn.functional.normalize(states[rows, columns].float(), dim=-1)
    return vectors, words, [captions[r] for r in rows]


def nearest_words(queries, bank, words: list[str], k: int = 1) -> list[list[str]]:
    """The k different words whose vectors point most nearly the same way as each query.

    queries: (q, width). bank: (n, width) unit vectors. words: n strings; a word may own many rows of the bank, and
    it ranks by its best one. Queries aren't normalised and may come in half
    precision: compare in the bank's dtype, or close words tie. Return q lists of k distinct words, nearest first. The
    bank can hold 250,000 rows.
    """
    import torch

    unit = torch.nn.functional.normalize(queries.float(), dim=-1)
    similarity = unit.to(bank.dtype) @ bank.T
    kinds = {word: i for i, word in enumerate(dict.fromkeys(words))}
    owner = torch.tensor([kinds[word] for word in words], device=bank.device)
    best = similarity.new_full((len(unit), len(kinds)), -torch.inf)
    best.scatter_reduce_(1, owner.expand(len(unit), -1), similarity, "amax")
    names = list(kinds)
    return [[names[i] for i in order] for order in best.topk(k, dim=-1).indices.tolist()]


def local_advantage(named: np.ndarray, on: np.ndarray, off: np.ndarray) -> float:
    """How much more often does the reader name the object at its own patches than elsewhere in the same photo?

    named: (patches,) bools, whether the patch's nearest word names the photo's main object. on, off: (patches,)
    bools marking patches on the object and patches that touch no annotated object. Patches in neither group are
    ignored. Return the share named on the object minus the share named off it.
    """
    return float(named[on].mean() - named[off].mean())


# ---- Text to compare with --------------------------------------------------------------------------------------------


@dataclass
class Bank:
    """Unit vectors of words, with the caption each one was read in."""

    vectors: object
    words: list[str]
    captions: list[str]


def load_captions(count: int, exclude: set[int]) -> list[str]:
    """One human caption for each of `count` COCO photos that this study doesn't show."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    table = pd.read_parquet(hf_hub_download(repo_type="dataset", **CAPTIONS))
    kept = [
        str(sentences[0]).strip()
        for image_id, sentences in zip(table["cocoid"], table["sentences"], strict=True)
        if int(image_id) not in exclude
    ]
    return kept[:count]


def contextual_bank(donor, captions: list[str], batch: int = 200) -> Bank:
    """Every word of every caption, as the model represents it in context at each bank layer."""
    import torch

    donor.tokenizer.padding_side = "right"
    chunks = {layer: [] for layer in BANK_LAYERS}
    words, sources = [], []
    for start in range(0, len(captions), batch):
        batch_captions = captions[start : start + batch]
        tokens = donor.tokenizer(
            batch_captions, return_tensors="pt", padding=True, return_offsets_mapping=True
        )
        offsets = tokens.pop("offset_mapping")
        with torch.inference_mode():
            hidden = donor.model.model.language_model(
                input_ids=tokens["input_ids"].to(donor.device),
                attention_mask=tokens["attention_mask"].to(donor.device),
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
        for layer in BANK_LAYERS:
            vectors, found, read_in = words_in_context(hidden[layer], offsets, batch_captions)
            chunks[layer].append(vectors)
        words += found  # the same at every layer
        sources += read_in
    vectors = torch.cat([torch.cat(chunks[layer]) for layer in BANK_LAYERS])
    return Bank(vectors, words * len(BANK_LAYERS), sources * len(BANK_LAYERS))


def raw_bank(donor, words: list[str]) -> Bank:
    """The same vocabulary as rows of the input embedding matrix (one-token words only)."""
    import torch

    vocabulary = sorted(set(words))
    tokens = [donor.tokenizer(" " + w, add_special_tokens=False)["input_ids"] for w in vocabulary]
    single = [(w, ids[0]) for w, ids in zip(vocabulary, tokens, strict=True) if len(ids) == 1]
    rows = donor.model.get_input_embeddings().weight[[i for _, i in single]].detach().float()
    vectors = torch.nn.functional.normalize(rows, dim=-1)
    return Bank(vectors, [w for w, _ in single], [""] * len(single))


def one_each(bank: Bank, vocabulary: list[str], seed: int = 0) -> Bank:
    """A caption dictionary no larger than the embedding matrix: one randomly drawn vector for each word."""
    words = np.array(bank.words)
    order = np.random.default_rng(seed).permutation(len(words))
    _, first = np.unique(words[order], return_index=True)
    rows = np.sort(order[first])
    rows = rows[np.isin(words[rows], vocabulary)].tolist()
    return Bank(bank.vectors[rows], [bank.words[i] for i in rows], [bank.captions[i] for i in rows])


# ---- The study -------------------------------------------------------------------------------------------------------


@dataclass
class Reading:
    """One photo's nearest words: words[reader, layer] is a list of k words per patch."""

    photo: Photo
    on: np.ndarray
    off: np.ndarray
    grid: tuple[int, int]
    words: dict[tuple[str, int], list[list[str]]]


def read(donor, photo: Photo, picture: np.ndarray, banks: dict[str, Bank], layers, k: int = 1) -> Reading:
    states, (rows, cols) = donor.states(picture, list(layers))
    return Reading(
        photo=photo,
        on=coverage(photo.mask, rows, cols) >= 0.9,
        off=coverage(photo.mask | photo.others, rows, cols) == 0,
        grid=(rows, cols),
        words={
            (reader, layer): nearest_words(states[i], bank.vectors, bank.words, k)
            for i, layer in enumerate(layers)
            for reader, bank in banks.items()
        },
    )


def named(reading: Reading, key: tuple[str, int]) -> np.ndarray:
    targets = names_for(reading.photo.label)
    return np.array([bool(targets & set(words[:1])) for words in reading.words[key]])


def main(argv: list[str] | None = None) -> dict:
    args = arguments(
        __doc__.splitlines()[0],
        argv,
        photos={"type": int, "default": 100, "help": "photos to read"},
        captions={"type": int, "default": 4000, "help": "captions in the word bank"},
    )
    if args.mine:
        use_mine(globals(), EXERCISES)
    from research_track.blocks.B10.donor import Donor

    everything = load_photos(size=SIZE, smallest=0.05, per_class=12)
    photos = [p for p in everything if usable(p)][: args.photos]
    donor = Donor()
    captions = load_captions(args.captions, {p.image_id for p in everything})
    contextual = contextual_bank(donor, captions)
    raw = raw_bank(donor, contextual.words)
    banks = {"in context": contextual, "one per word": one_each(contextual, raw.words), "raw embedding": raw}
    print(
        f"{len(photos)} photos on a 14 x 14 grid; word bank: {len(captions)} captions, "
        f"{len(contextual.words):,} contextual vectors at layers {BANK_LAYERS}, "
        f"{len(raw.words):,} raw embeddings, {len(banks['one per word'].words):,} in the caption dictionary of that size"
    )

    readings = [read(donor, p, p.pixels, banks, QUERY_LAYERS) for p in photos]
    # Even photos choose the layer, odd photos report it.
    choose, report = readings[::2], readings[1::2]
    single = sum(bool(names_for(r.photo.label) & set(raw.words)) for r in report)
    print(f"The embedding matrix has a word for the object in {single} of the {len(report)} report photos")
    table = {}
    print(f"\nPatches whose nearest word names the object ({len(report)} report photos)")
    print(f"{'':16s}{'layer':>6s}{'on it':>9s}{'elsewhere':>11s}{'difference, 95% interval over photos':>40s}")
    for reader in banks:
        for layer in QUERY_LAYERS:
            hits = [named(r, (reader, layer)) for r in report]
            on = np.array([h[r.on].mean() for h, r in zip(hits, report, strict=True)])
            off = np.array([h[r.off].mean() for h, r in zip(hits, report, strict=True)])
            gap = np.array([local_advantage(h, r.on, r.off) for h, r in zip(hits, report, strict=True)])
            table[reader, layer] = (on, off, gap)
            mean, low, high = (100 * v for v in paired_interval(gap))
            print(f"{reader:16s}{layer:6d}{100 * on.mean():8.1f}%{100 * off.mean():10.1f}%{mean:+22.1f}  [{low:+.1f}, {high:+.1f}]")
    best = max(
        QUERY_LAYERS,
        key=lambda layer: np.mean(
            [local_advantage(named(r, ("in context", layer)), r.on, r.off) for r in choose]
        ),
    )
    print(f"\nLayer {best} has the largest difference on the other {len(choose)} photos, so we use it below.")

    print("\nThe same difference, against background as far from the photo's centre as the object patch")
    for reader, layer in dict.fromkeys([*((r, best) for r in banks), *((r, QUERY_LAYERS[-1]) for r in banks)]):
        gap = measured(np.array([matched_advantage(named(r, (reader, layer)), r.on, r.off, r.grid) for r in report]))
        mean, low, high = (100 * v for v in paired_interval(gap))
        print(f"{reader:16s}{layer:6d}{mean:+8.1f}  [{low:+.1f}, {high:+.1f}]  {len(gap)} photos")
    last = QUERY_LAYERS[-1]
    mean, low, high = (100 * v for v in paired_interval(table["one per word", last][2] - table["raw embedding", last][2]))
    print(f"Layer {last}, one caption vector per word minus embedding matrix, paired by photo: {mean:+.1f} [{low:+.1f}, {high:+.1f}]")

    describe(donor, report, banks, best)
    close, far = np.array([by_distance(r, named(r, ("in context", best))) for r in report]).T
    print(
        f"\nElsewhere in the photo, patches that name the object: {100 * np.nanmean(close):.1f}% within {NEAR} pixels of it, "
        f"{100 * np.nanmean(far):.1f}% further away"
    )
    own, any_patch, ceiling = colour_check(report, ("in context", best))
    mean, low, high = (100 * v for v in paired_interval(own - any_patch))
    print(
        f"\nPatches that say a colour, {len(own)} photos: it covers {100 * own.mean():.0f}% of the patch, and "
        f"{100 * any_patch.mean():.0f}% of any colour-saying patch in the photo. Difference {mean:+.1f} [{low:+.1f}, {high:+.1f}]. "
        f"The best possible word would cover {100 * ceiling.mean():.0f}%."
    )
    holes = empty_patches(donor, [r.photo for r in report], banks, best)
    names = list(holes)
    print("\nWhat do empty patches say? Share that name the hidden object")
    for name, values in holes.items():
        mean, low, high = (100 * v for v in paired_interval(measured(values)))
        print(f"  {name:48s}{mean:6.1f}%  [{low:.1f}, {high:.1f}]  {len(measured(values))} photos, none in {(values == 0).sum()}")
    print("  Paired by photo, in points")
    for name, a, b in (
        ("object-shaped hole minus box-shaped hole", 1, 3),
        ("the same, with equal area hidden", 2, 3),
        ("background: object-shaped hole minus untouched", 5, 4),
        ("background: box-shaped hole minus untouched", 6, 4),
        ("background: object-shaped hole minus box-shaped hole", 5, 6),
    ):
        differences = measured(holes[names[a]] - holes[names[b]])
        mean, low, high = (100 * v for v in paired_interval(differences))
        print(f"    {name:58s}{mean:+6.1f}  [{low:+.1f}, {high:+.1f}]  {len(differences)} photos")
    if not args.no_figure:
        draw(donor, report, table, holes, banks, best)
    return {"table": table, "holes": holes, "best": best}


def usable(photo: Photo) -> bool:
    """At least four patches on the object, and four on plain background."""
    side = SIZE // 32
    on = coverage(photo.mask, side, side) >= 0.9
    off = coverage(photo.mask | photo.others, side, side) == 0
    return bool(on.sum() >= 4 and off.sum() >= 4)


def matched_advantage(hits: np.ndarray, on: np.ndarray, off: np.ndarray, grid: tuple[int, int], reach: float = 0.5) -> float:
    """`local_advantage`, but each object patch meets background patches as far from the photo's centre as itself.

    Objects tend to lie in the middle, so a word that always sits there would look local. "As far" means within `reach`
    patches. Object patches without such a partner are left out, and a photo with none gives nan.
    """
    rows, cols = np.indices(grid).reshape(2, -1)
    distance = np.hypot(rows - (grid[0] - 1) / 2, cols - (grid[1] - 1) / 2)
    partners = off & (np.abs(distance[on][:, None] - distance) <= reach + 1e-9)
    paired = partners.any(1)
    if not paired.any():
        return np.nan
    return float((hits[on][paired] - (partners[paired] @ hits.astype(float)) / partners[paired].sum(1)).mean())


NEAR = 64  # pixels, two patches
FUNCTION = (
    "a an the and is are of in on to with at by for from it its that this there some one his her their while be has "
    "have as or up out down over into through near next"
)
COLOURS = "white black gray grey silver red orange yellow green blue purple pink brown tan beige"


def describe(donor, report: list[Reading], banks: dict[str, Bank], layer: int) -> None:
    """What do the object's own patches say, and which layer of the caption reading do they match?"""
    import torch

    bank = banks["in context"]
    draws = [one_each(bank, banks["raw embedding"].words, seed) for seed in range(5)]
    gaps = [[] for _ in draws]
    kinds, others, sources = Counter(), Counter(), Counter()
    for reading in report:
        targets = names_for(reading.photo.label)
        for on, (word, *_) in zip(reading.on, reading.words["in context", layer], strict=True):
            if on:
                named_it = word in targets
                kind = "colour" if word in COLOURS.split() else "grammar" if word in FUNCTION.split() else "something else"
                kinds["the object" if named_it else kind] += 1
                others[word] += kind == "something else" and not named_it
        states, _ = donor.states(reading.photo.pixels, [layer])
        unit = torch.nn.functional.normalize(states[0].float(), dim=-1).to(bank.vectors.dtype)
        rows = (unit @ bank.vectors.T).argmax(-1)
        sources.update((rows // (len(bank.words) // len(BANK_LAYERS))).tolist())
        for gap, small in zip(gaps, draws, strict=True):
            hits = np.array([word in targets for (word,) in nearest_words(states[0], small.vectors, small.words)])
            gap.append(local_advantage(hits, reading.on, reading.off))
    total = kinds.total()
    print(f"\nLayer {layer}, all {total} patches on the object pooled: the nearest word is")
    print("  " + ", ".join(f"{kind} {100 * n / total:.0f}%" for kind, n in kinds.most_common()))
    print("  other words:", ", ".join(word for word, _ in others.most_common(20)))
    word = others.most_common(1)[0][0]
    said = [sum(first == word for first, *_ in reading.words["in context", layer]) for reading in report]
    print(
        f"  the first of them, '{word}', is said by {sum(said)} patches in {np.count_nonzero(said)} photos, "
        f"and the captions contain it {bank.words.count(word) // len(BANK_LAYERS)} times"
    )
    shares = ", ".join(f"{BANK_LAYERS[i]}: {100 * sources[i] / sources.total():.0f}%" for i in range(len(BANK_LAYERS)))
    print(f"  the nearest caption word was read at layer {shares}")
    print("  one caption vector per word, five random draws, difference in points: " + ", ".join(f"{100 * np.mean(g):.1f}" for g in gaps))


REFERENCE = {
    "white": (245, 245, 245), "black": (20, 20, 20), "gray": (128, 128, 128), "red": (190, 30, 40),
    "orange": (240, 130, 30), "yellow": (240, 215, 50), "green": (60, 130, 55), "blue": (50, 90, 180),
    "purple": (120, 50, 140), "pink": (235, 140, 175), "brown": (110, 70, 40), "tan": (205, 175, 135),
}  # fmt: skip
SAME_COLOUR = {"grey": "gray", "silver": "gray", "beige": "tan"}


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0 to 255) to CIELAB, where distances roughly match how different two colours look."""
    c = np.asarray(rgb, float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz /= np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def by_distance(reading: Reading, hits: np.ndarray) -> tuple[float, float]:
    """Share of the patches elsewhere that name the object, close to it and further away (nan if there are none)."""
    rows, cols = reading.grid
    side = SIZE // rows
    centres = (np.stack(np.divmod(np.arange(rows * cols), cols), 1) + 0.5) * side
    pixels = np.argwhere(reading.photo.mask) + 0.5  # the middle of each pixel, like `centres`
    gap = np.array([np.hypot(*(pixels - centre).T).min() for centre in centres])
    groups = (reading.off & (gap <= NEAR), reading.off & (gap > NEAR))
    return tuple(hits[group].mean() if group.any() else np.nan for group in groups)


def colour_check(report: list[Reading], key: tuple[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """When a patch's word is a colour, how much of the patch has it? Three shares per photo.

    First the patch's own colour word. Then the words of all colour-saying patches in the same photo, so a mostly white
    photo scores high on both. Last the best word there is for the patch.
    """
    names = list(REFERENCE)
    anchors = to_lab(np.array(list(REFERENCE.values())))
    own, any_patch, ceiling = [], [], []
    for reading in report:
        rows, cols = reading.grid
        side = SIZE // rows
        said = [(i, SAME_COLOUR.get(w, w)) for i, (w, *_) in enumerate(reading.words[key]) if w in COLOURS.split()]
        if len(said) < 3:
            continue
        pixels = reading.photo.pixels.reshape(rows, side, cols, side, 3).swapaxes(1, 2).reshape(rows * cols, -1, 3)
        nearest = ((to_lab(pixels)[:, :, None] - anchors) ** 2).sum(-1).argmin(-1)
        share = np.stack([(nearest == k).mean(1) for k in range(len(names))], 1)
        patches, colours = [i for i, _ in said], [names.index(w) for _, w in said]
        own.append(share[patches, colours].mean())
        any_patch.append(share[np.ix_(patches, colours)].mean())
        ceiling.append(share[patches].max(1).mean())
    return np.array(own), np.array(any_patch), np.array(ceiling)


def measured(values: np.ndarray) -> np.ndarray:
    return values[~np.isnan(values)]


def empty_patches(donor, photos: list[Photo], banks: dict[str, Bank], layer: int) -> dict[str, np.ndarray]:
    """Paint the object out, then read the patches that no longer show a single pixel of the photo.

    Every row has one number per photo. It is nan where the photo has too little background, either to hide as much as
    the box does or to move the box there, so a difference between two rows only uses photos that have both.
    """
    names = (
        "photo untouched, patches on the object",
        "object-shaped hole, patches inside it",
        "that hole and more grey elsewhere, same patches",
        "box-shaped hole, same patches",
        "photo untouched, background patches",
        "object-shaped hole over them instead",
        "box-shaped hole over them instead",
    )
    out = {name: np.full(len(photos), np.nan) for name in names}
    only = {"in context": banks["in context"]}
    side = SIZE // 32
    for i, photo in enumerate(photos):
        hole = grow(photo.mask, 6)
        box = box_of(hole)
        # Hide exactly as much of the photo as the box does, but away from the object.
        extra = extra_pixels(hole, photo.others, seed=photo.image_id)
        colour = photo.pixels[~hole].mean(0).astype(np.uint8)
        inside = coverage(hole, side, side) == 1
        jobs = {0: (None, inside), 1: (hole, inside), 3: (box, inside)}
        if extra is not None:
            jobs[2] = (hole | extra, inside)
        there = move_mask(box, hole | photo.others, step=16)
        if there is not None:
            moved = np.roll(hole, tuple(np.argwhere(there)[0] - np.argwhere(box)[0]), (0, 1))
            elsewhere = coverage(moved, side, side) == 1
            jobs |= {4: (None, elsewhere), 5: (moved, elsewhere), 6: (there, elsewhere)} if elsewhere.any() else {}
        for row, (area, where) in jobs.items():
            picture = photo.pixels if area is None else paint(photo.pixels, area, colour)
            reading = read(donor, photo, picture, only, [layer])
            out[names[row]][i] = named(reading, ("in context", layer))[where].mean()
    return out


def write_words(ax, reading: Reading, key: tuple[str, int], picture: np.ndarray, title: str) -> None:
    """Print the nearest word of every second patch, like the dark squares of a chessboard, on top of the picture."""
    from matplotlib.patheffects import withStroke

    rows, cols = reading.grid
    step = SIZE // rows
    targets = names_for(reading.photo.label)
    ax.imshow(picture, alpha=0.4)
    for i, words in enumerate(reading.words[key]):
        if (i // cols + i % cols) % 2:
            continue
        hit = words[0] in targets
        ax.text(
            (i % cols + 0.5) * step,
            (i // cols + 0.5) * step,
            words[0][:10],
            ha="center",
            va="center",
            fontsize=9,
            path_effects=[withStroke(linewidth=2, foreground="white")],
            color=COLORS["changed"] if hit else "black",
            weight="bold" if hit else "normal",
        )
    ax.contour(reading.photo.mask, levels=[0.5], colors=[COLORS["changed"]], linewidths=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def blind_sheet(report: list[Reading], key: tuple[str, int], seed: int = 0) -> None:
    """Eight photos, one marked patch each, and two word lists: one is the patch's own, one comes from another patch.

    The marked patch is the one nearest the object's centre. The other patch shows no annotated object. Judge first,
    then read figures/w47_key.txt.
    """
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    known, chosen = credits(), []
    for reading in report:
        if reading.photo.image_id in known and reading.photo.label not in {r.photo.label for r in chosen}:
            chosen.append(reading)
    chosen, key_lines = chosen[:8], []
    fig, axes = plt.subplots(2, 4, figsize=(13, 8.2), layout="constrained")
    for n, (ax, reading) in enumerate(zip(axes.flat, chosen, strict=False), 1):
        rows, cols = reading.grid
        step = SIZE // rows
        spots = np.stack(np.unravel_index(np.arange(rows * cols), (rows, cols)), 1)
        centre = np.argwhere(reading.photo.mask).mean(0) / step - 0.5
        on = np.flatnonzero(reading.on)
        own = int(on[((spots[on] - centre) ** 2).sum(1).argmin()])
        other = int(rng.choice(np.flatnonzero(reading.off)))
        lists = [", ".join(reading.words[key][patch][:5]) for patch in (own, other)]
        own_is_a = bool(rng.integers(2))
        a, b = lists if own_is_a else lists[::-1]
        ax.imshow(reading.photo.pixels)
        y, x = spots[own] * step
        for colour, width in (("white", 6), (COLORS["changed"], 2.5)):  # a white rim shows on red objects too
            ax.add_patch(plt.Rectangle((x, y), step, step, fill=False, ec=colour, lw=width))
        ax.set_title(f"{n}", fontsize=12, weight="bold")
        ax.set_xlabel(f"A: {a}\nB: {b}", fontsize=8)
        ax.set(xticks=[], yticks=[])
        key_lines.append(f"{n}. {'A' if own_is_a else 'B'}  ({reading.photo.label})")
    fig.suptitle("Which words belong to the red square, A, B or can't tell?", fontsize=13)
    path = save(fig, "w47_blind")
    path.with_name("w47_key.txt").write_text("\n".join(key_lines) + "\n")
    print("\nPhotos on the sheet", *(credit(r.photo) for r in chosen), sep="\n  ")


def draw(donor, report, table, holes, banks, best) -> None:
    import matplotlib.pyplot as plt

    blind_sheet([read(donor, r.photo, r.photo.pixels, {"in context": banks["in context"]}, [best], 5) for r in report], ("in context", best))

    # Rule fixed before looking: the three report photos with the most patches on the object, one per kind of object.
    known = credits()
    printable = [r for r in report if r.photo.image_id in known]
    ranked = sorted(printable, key=lambda r: -int(r.on.sum()))
    shown = [r for i, r in enumerate(ranked) if r.photo.label not in {q.photo.label for q in ranked[:i]}][:3]
    fig, axes = plt.subplots(3, 2, figsize=(13, 19.6), layout="constrained")
    for row, reading in zip(axes, shown, strict=True):
        for ax, reader, title in (
            (row[0], "raw embedding", "nearest row of the embedding matrix"),
            (row[1], "in context", "nearest word in somebody's caption"),
        ):
            write_words(ax, reading, (reader, best), reading.photo.pixels, title)
    fig.suptitle(
        f"What does an image patch say? Qwen3-VL-2B, layer {best}\nevery second patch; red names the outlined object",
        fontsize=14,
    )
    save(fig, "w47_words")
    print("\nPhotos shown", *(credit(r.photo) for r in shown), sep="\n  ")

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", width_ratios=(1.2, 1))
    colours = {"in context": COLORS["main"], "one per word": COLORS["extra"], "raw embedding": COLORS["warm"]}
    labels = {"in context": "all caption words", "one per word": "one caption vector per word", "raw embedding": "embedding matrix"}
    for reader, colour in colours.items():
        for part, style in ((0, "-"), (1, "--")):
            stats = [paired_interval(100 * table[reader, layer][part]) for layer in QUERY_LAYERS]
            mean, low, high = np.array(stats).T
            left.errorbar(
                QUERY_LAYERS, mean, (mean - low, high - mean), color=colour, ls=style, marker="o", capsize=3,
                label=labels[reader] if part == 0 else None,
            )
    left.set_xlabel("layer of the language model")
    left.set_ylabel("patches that name the object (%)")
    left.set_ylim(0, 33)
    left.legend(fontsize=8, title="solid: on the object, dashed: elsewhere", title_fontsize=8, loc="upper right")
    left.set_title("Do patches say what they show?")
    for y, (name, values) in enumerate(holes.items()):
        mean, low, high = (100 * v for v in paired_interval(measured(values)))
        right.barh(y, mean, color=COLORS["main"] if "untouched" in name else COLORS["extra"], height=0.6)
        right.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color="black", capsize=3)
    right.set_yticks(range(len(holes)), [name.replace(", ", "\n") for name in holes], fontsize=9)
    right.invert_yaxis()
    right.set_xlabel("patches that name the object (%)")
    right.set_title("Do they say what they don't show? \nGreen: these patches show one flat colour")
    save(fig, "w47_empty")


if __name__ == "__main__":
    main()
