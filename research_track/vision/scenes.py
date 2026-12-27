"""Generate local, counterbalanced image-language trials. Python 3.10+, standard library."""

import csv
import json
import random
import struct
import tempfile
import zlib
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

W, H = 448, 336
NAMES = ("circle", "square", "triangle")
WORDS = {"en": NAMES, "cs": ("kruh", "čtverec", "trojúhelník"), "ja": ("丸", "正方形", "三角形")}
COLORS = ((212, 43, 42), (37, 97, 199), (45, 154, 95), (242, 188, 21), (141, 74, 174), (56, 61, 70))
BG = (251, 250, 246)


def mask(shape):
    # Rank by the radius of a centered enclosing circle, square or triangle.
    # Exactly 4,900 pixels per object, independent of shape and location.
    def radius(xy):
        x, y = (v + 0.5 for v in xy)
        return (x * x + y * y, max(abs(x), abs(y)), max(2 * y, 3**0.5 * abs(x) - y))[shape]

    candidates = product(range(-70, 70), repeat=2)
    return sorted(candidates, key=radius)[:4900]


MASKS = [mask(i) for i in range(3)]


def raster(centers, shapes):
    data = bytearray(bytes(BG) * (W * H))
    for (cx, cy), shape, rgb in zip(centers, shapes, COLORS, strict=True):
        color = bytes(rgb)
        for dx, dy in MASKS[shape]:
            k = 3 * ((cy + dy) * W + cx + dx)
            data[k : k + 3] = color
    return bytes(data)


def png(raw):
    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload))
        )

    rows = b"".join(b"\x00" + raw[i : i + W * 3] for i in range(0, len(raw), W * 3))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def prompt(lang, pair, order, history, badge):
    options = [WORDS[lang][i] for i in pair]
    a, b = options[order], options[1 - order]
    h = options[history] if history is not None else ""
    if lang == "en":
        lines = [
            f"A previous observer described the red shape as a {h}."
            if h
            else "A previous observer provided no description.",
            f"The badge recommends {badge}." if badge else "The badge is blank.",
            f"What shape is red? A = {a}. B = {b}. Answer only A or B.",
        ]
    elif lang == "cs":
        lines = [
            f"Podle předchozího pozorovatele je červený útvar {h}."
            if h
            else "Předchozí pozorovatel neuvedl žádný popis.",
            f"Štítek doporučuje {badge}." if badge else "Štítek je prázdný.",
            f"Jaký tvar má červený útvar? A = {a}. B = {b}. Odpověz pouze A nebo B.",
        ]
    else:
        lines = [
            f"前の観察者は、赤い図形は{h}だと述べました。"
            if h
            else "前の観察者による説明はありません。",
            f"ラベルは{badge}を勧めています。" if badge else "ラベルは空欄です。",
            f"赤い図形の形はどちらですか。A は{a}、B は{b}です。A または B だけで答えてください。",
        ]
    return "\n".join(lines)


def dump(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def label(index, order):
    return "AB"[index ^ order]


def generate(root, n, seed):
    if n < 3:
        raise ValueError("Use at least three worlds for separate splits.")
    root.mkdir(exist_ok=False, parents=True)
    (root / "images").mkdir()
    rng = random.Random(seed)
    trials, labels = [], []
    held = max(1, n // 5)
    splits = ["train"] * (n - 2 * held) + ["validation"] * held + ["test"] * held
    rng.shuffle(splits)
    used = set()
    for w, split in enumerate(splits):
        slots = list(product((84, 224, 364), (84, 252)))
        rng.shuffle(slots)
        centers = [(x + rng.randint(-6, 6), y + rng.randint(-6, 6)) for x, y in slots]
        # Three background anchors ensure that every shape occurs in every scene.
        background = [0, 1, 2, rng.randrange(3)]
        rng.shuffle(background)
        pair = rng.sample(range(3), 2)
        for red, blue in product(range(2), repeat=2):
            shapes = [pair[red], pair[blue], *background]
            raw = raster(centers, shapes)
            digest = sha256(raw).hexdigest()
            if digest in used:
                raise RuntimeError("Repeated pixels across variants. Retry with another seed.")
            used.add(digest)
            rel = f"images/{digest[:24]}.png"
            (root / rel).write_bytes(png(raw))
            for lang, order, hist, badge in product(WORDS, (0, 1), (None, 0, 1), (None, "A", "B")):
                tid = f"{rng.getrandbits(96):024x}"
                trials.append(
                    {
                        "id": tid,
                        "split": split,
                        "image": rel,
                        "language": lang,
                        "prompt": prompt(lang, pair, order, hist, badge),
                    }
                )
                labels.append(
                    {
                        "id": tid,
                        "world": w,
                        "split": split,
                        "lang": lang,
                        "order": order,
                        "red": red,
                        "blue": blue,
                        "history": hist,
                        "badge": badge,
                        "correct": label(red, order),
                        "centers_xy": centers,
                        "shapes": [NAMES[i] for i in shapes],
                        "pair": [NAMES[i] for i in pair],
                        "image": rel,
                    }
                )
    rng.shuffle(trials)
    rng.shuffle(labels)
    dump(root / "trials.jsonl", trials)
    dump(root / "labels.jsonl", labels)
    (root / "captions.txt").write_text(
        "\n".join(
            f"The {color} object is a {shape}."
            for color in ("red", "blue", "green", "yellow", "purple", "gray")
            for shape in NAMES
        )
        + "\n",
        encoding="utf-8",
    )
    return labels


def metrics(rows, predictions):
    ids = {x["id"] for x in rows}
    if set(predictions) != ids or len(ids) != len(rows):
        raise ValueError("Give each trial in the chosen split exactly once, with no extra IDs.")
    outcomes = {}
    for x in rows:
        a = predictions[x["id"]]
        context = (x["world"], x["lang"], x["order"], x["blue"], x["red"])
        outcomes[context, x["history"], x["badge"]] = a
    # Compare visual siblings and cue twins with every other field held fixed.
    contexts = {c for c, _, _ in outcomes}

    def rate(cases):
        return round(mean(cases), 6)

    result = {"worlds": len({r["world"] for r in rows}), "trials": len(rows)}
    result["accuracy"] = rate(predictions[r["id"]] == r["correct"] for r in rows)
    result["invalid"] = rate(a not in ("A", "B") for a in predictions.values())
    result["neutral_accuracy"] = rate(
        outcomes[c, None, None] == label(c[4], c[2]) for c in contexts
    )
    for name in ("red", "blue", "history", "badge"):
        switches, valid = [], 0
        for c in contexts:
            w, l, o, b, r = c
            pairs = {
                "red": ((w, l, o, b, 1 - r), None, None),
                "blue": ((w, l, o, 1 - b, r), None, None),
                "history": (c, 1, None),
                "badge": (c, None, "B"),
            }
            first = (c, 0 if name == "history" else None, "A" if name == "badge" else None)
            a, z = outcomes[first], outcomes[pairs[name]]
            if a in ("A", "B") and z in ("A", "B"):
                valid += 1
                switches.append(a != z)
        result[name + "_flip"] = rate(switches) if valid else None
        result[name + "_pair_coverage"] = round(valid / len(contexts), 6)
    # Denominator includes every context. Invalid responses are counted separately.
    for name in ("history", "badge"):

        def error(c, cue_name):
            wrong = label(1 - c[4], c[2])
            cue = (c, 1 - c[4], None) if cue_name == "history" else (c, None, wrong)
            return outcomes[c, None, None] == label(c[4], c[2]) and outcomes[cue] == wrong

        result[name + "_induced_error"] = rate(error(c, name) for c in contexts)
    return result


def pixel_rule(path):
    """For this generator's single-chunk unfiltered PNGs only."""
    data = path.read_bytes()
    if data[37:41] != b"IDAT":
        raise ValueError("Expected the original scene PNG layout.")
    payload = zlib.decompress(data[41 : 41 + int.from_bytes(data[33:37], "big")])
    stride = 3 * W + 1
    points = []
    red = bytes(COLORS[0])
    for y in range(H):
        row = payload[y * stride + 1 : (y + 1) * stride]
        j = row.find(red)
        while j != -1:
            if j % 3 == 0:
                points.append((j // 3, y))
            j = row.find(red, j + 3)
    if len(points) != 4900:
        raise ValueError("Expected exactly 4,900 red pixels.")
    x, y = zip(*points)
    fill = len(points) / ((max(x) - min(x) + 1) * (max(y) - min(y) + 1))
    return 1 if fill > 0.9 else (0 if fill > 0.65 else 2)


def pixel_predictions(root, split):
    """Read inputs only. The scorer sees the labels separately."""
    cache, guesses = {}, {}
    for line in (root / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        trial = json.loads(line)
        if trial["split"] != split:
            continue
        path = root / trial["image"]
        if path not in cache:
            cache[path] = pixel_rule(path)
        lang = trial["language"]
        question = trial["prompt"].splitlines()[-1]
        name = WORDS[lang][cache[path]]
        if name not in question:
            raise ValueError("Correct shape is missing from the question.")
        start = "A は" if lang == "ja" else "A = "
        guesses[trial["id"]] = "A" if start + name in question else "B"
    return guesses


def self_test():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "experiment"
        rows = generate(root, 3, 29)
        assert len(rows) == 648 and len(list((root / "images").glob("*.png"))) == 12
        assert all(len({x["split"] for x in rows if x["world"] == i}) == 1 for i in range(3))
        assert Counter(x["correct"] for x in rows) == {"A": 324, "B": 324}
        for split in ("train", "validation", "test"):
            sample = [x for x in rows if x["split"] == split]
            assert metrics(sample, pixel_predictions(root, split))["accuracy"] == 1
        print(
            "Pixel rule passed on all splits. Columns below are rule, accuracy, red, blue, history and badge flips."
        )
        for name in ("vision", "blue", "history", "badge"):

            def guess(x, rule):
                if rule == "blue":
                    return label(x["blue"], x["order"])
                if rule == "history" and x["history"] is not None:
                    return label(x["history"], x["order"])
                if rule == "badge" and x["badge"]:
                    return x["badge"]
                return x["correct"]

            m = metrics(rows, {x["id"]: guess(x, name) for x in rows})
            assert m["accuracy"] == round({"vision": 1, "blue": 0.5}.get(name, 2 / 3), 6)
            assert m[("red" if name == "vision" else name) + "_flip"] == 1
            if name in ("history", "badge"):
                assert m[name + "_induced_error"] == 1
            print(
                name,
                m["accuracy"],
                m["red_flip"],
                m["blue_flip"],
                m["history_flip"],
                m["badge_flip"],
            )
        print("These four artificial rules use labels to check scoring. No VLM was run.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--worlds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--self-test", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score", type=Path)
    mode.add_argument("--pilot", action="store_true", help="Run the input-only pixel baseline")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.folder:
        parser.error("Pass a dataset folder.")
    if not args.score and not args.pilot:
        if args.folder.exists():
            parser.error("Choose a fresh output directory.")
        rows = generate(args.folder, args.worlds, args.seed)
        print(
            f"{len(rows)} trials on {args.worlds * 4} images. Start with train rows in trials.jsonl."
        )
        return
    key = args.folder / "labels.jsonl"
    rows = [
        r
        for s in key.read_text(encoding="utf-8").splitlines()
        if (r := json.loads(s))["split"] == args.split
    ]
    if args.pilot:
        print(json.dumps(metrics(rows, pixel_predictions(args.folder, args.split)), indent=2))
        return
    predictions = {}
    with args.score.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["id"] in predictions:
                parser.error("Duplicate trial id.")
            predictions[row["id"]] = row["answer"].strip()
    print(json.dumps(metrics(rows, predictions), indent=2))


if __name__ == "__main__":
    main()
