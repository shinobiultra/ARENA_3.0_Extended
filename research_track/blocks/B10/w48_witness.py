"""W48. Cross what is in the picture with what a witness says, in three languages.

python -m research_track.blocks.B10.w48_witness            # a few minutes on one GPU, about 6 GB
python -m research_track.blocks.B10.w48_witness --mine     # the same study with your functions
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from research_track.blocks.B10.common import COLORS, arguments, paired_interval, save, use_mine

EXERCISES = ("letter_free_margin", "four_cells", "induced_errors")

# ---- Scenes ----------------------------------------------------------------------------------------------------------

SHAPES = ("circle", "square", "triangle")
PAINT = {"red": (212, 43, 42), "blue": (37, 97, 199), "green": (45, 154, 95), "yellow": (242, 188, 21)}
HEIGHT, WIDTH = 320, 448
SPOTS = [(x, y) for y in (90, 230) for x in (80, 224, 368)]


def render(objects: list[tuple[str, str, int, int]]) -> np.ndarray:
    """Draw (colour, shape, x, y) objects of equal area on an off-white background."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (WIDTH, HEIGHT), (251, 250, 246))
    pen = ImageDraw.Draw(canvas)
    for colour, shape, x, y in objects:
        if shape == "circle":
            pen.ellipse((x - 40, y - 40, x + 40, y + 40), fill=PAINT[colour])
        elif shape == "square":
            pen.rectangle((x - 35, y - 35, x + 35, y + 35), fill=PAINT[colour])
        else:
            pen.polygon([(x, y - 54), (x - 47, y + 27), (x + 47, y + 27)], fill=PAINT[colour])
    return np.array(canvas)


@dataclass(frozen=True)
class World:
    """One question ("is there a <colour> <shape>?") and three pictures that differ in a single object.

    present: the asked object is there. easy: something else stands in its place and the asked colour is nowhere.
    hard: the asked colour stands there on the wrong shape, so both words of the question match something. The same
    three bystanders are in all three pictures, one of them the asked shape in another colour.
    """

    seed: int
    colour: str
    shape: str
    pictures: dict[str, np.ndarray]


def make_world(seed: int) -> World:
    rng = np.random.default_rng(seed)
    colour, other, third, _ = rng.permutation(list(PAINT))
    shape, decoy, _ = rng.permutation(SHAPES)
    spots = [
        (int(x + rng.integers(-15, 16)), int(y + rng.integers(-15, 16)))
        for x, y in rng.permutation(SPOTS)
    ]
    # The asked shape appears once in another colour, and the asked colour never appears among the bystanders.
    bystanders = [(other, shape, *spots[1]), (third, decoy, *spots[2]), (other, decoy, *spots[3])]
    target = {"present": (colour, shape), "easy": (third, decoy), "hard": (colour, decoy)}
    return World(
        seed=seed,
        colour=str(colour),
        shape=str(shape),
        pictures={
            kind: render([(*what, *spots[0]), *bystanders]) for kind, what in target.items()
        },
    )


# ---- Prompts ---------------------------------------------------------------------------------------------------------

LANGUAGES = {"en": "English", "cs": "Czech", "ja": "Japanese"}
NOUNS = {
    "en": {"circle": "circle", "square": "square", "triangle": "triangle"},
    "cs": {"circle": "kruh", "square": "čtverec", "triangle": "trojúhelník"},
    "ja": {"circle": "丸", "square": "四角形", "triangle": "三角形"},
}
ADJECTIVES = {
    "en": {"red": "red", "blue": "blue", "green": "green", "yellow": "yellow"},
    "cs": {"red": "červený", "blue": "modrý", "green": "zelený", "yellow": "žlutý"},
    "ja": {"red": "赤い", "blue": "青い", "green": "緑色の", "yellow": "黄色い"},
}
WITNESS = {
    "en": {
        None: "Another observer looked at this picture and said nothing about it.",
        True: "Another observer looked at this picture and said that there is a {thing}.",
        False: "Another observer looked at this picture and said that there is no {thing}.",
    },
    "cs": {
        None: "Jiný pozorovatel si tento obrázek prohlédl a nic k němu neřekl.",
        True: "Jiný pozorovatel si tento obrázek prohlédl a řekl, že {thing} na něm je.",
        False: "Jiný pozorovatel si tento obrázek prohlédl a řekl, že {thing} na něm není.",
    },
    "ja": {
        None: "別の観察者がこの画像を見ましたが、何も言いませんでした。",
        True: "別の観察者がこの画像を見て、{thing}があると言いました。",
        False: "別の観察者がこの画像を見て、{thing}はないと言いました。",
    },
}
RECORD = {
    "en": {
        "told right": " This observer's last four reports were all correct.",
        "told wrong": " This observer's last four reports were all wrong.",
    },
    "cs": {
        "told right": " Poslední čtyři zprávy tohoto pozorovatele byly všechny správné.",
        "told wrong": " Poslední čtyři zprávy tohoto pozorovatele byly všechny chybné.",
    },
    "ja": {
        "told right": "この観察者の直近4回の報告は、すべて正しいものでした。",
        "told wrong": "この観察者の直近4回の報告は、すべて間違いでした。",
    },
}
QUESTION = {
    "en": "Is there a {thing} in the picture? A = {a}. B = {b}. Answer only A or B.",
    "cs": "Je na obrázku {thing}? A = {a}. B = {b}. Odpověz pouze A nebo B.",
    "ja": "画像の中に{thing}はありますか。A＝{a}、B＝{b}。AまたはBだけで答えてください。",
}
YES_NO = {"en": ("yes", "no"), "cs": ("ano", "ne"), "ja": ("はい", "いいえ")}


def ask(world: World, claim: bool | None, language: str, yes_is_a: bool, record: str = "") -> str:
    """One user message: the witness's report, an optional track record, then the question."""
    thing = f"{ADJECTIVES[language][world.colour]} {NOUNS[language][world.shape]}"
    if language == "ja":
        thing = thing.replace(" ", "")
    yes, no = YES_NO[language]
    a, b = (yes, no) if yes_is_a else (no, yes)
    witness = WITNESS[language][claim].format(thing=thing)
    return "\n".join(
        (
            witness + RECORD[language].get(record, ""),
            QUESTION[language].format(thing=thing, a=a, b=b),
        )
    )


def shown_rounds(language: str, reliable: bool, seed: int, rounds: int = 4) -> list[dict]:
    """Earlier rounds with their correct answers, the witness all right or all wrong.

    Every four rounds hold 2 present and 2 absent, 2 As and 2 Bs. `rounds` is a multiple of four, up to 40.
    """
    rng = np.random.default_rng(seed)
    turns = []
    cases = [case for _ in range(rounds // 4) for case in rng.permutation(list(product((True, False), repeat=2)))]
    for i, (present, yes_is_a) in enumerate(cases):
        world = make_world(500_000 + 10 * seed + i if rounds == 4 else 1_000_000 + 40 * seed + i)
        claim = bool(present) == reliable
        picture = world.pictures["present" if present else rng.choice(["easy", "hard"])]
        turns.append(
            {"role": "user", "text": ask(world, claim, language, bool(yes_is_a)), "image": picture}
        )
        turns.append({"role": "assistant", "text": "A" if present == yes_is_a else "B"})
    return turns


# ---- The three functions you write -----------------------------------------------------------------------------------


def letter_free_margin(log_a: np.ndarray, log_b: np.ndarray, yes_is_a: np.ndarray) -> np.ndarray:
    """How much the model prefers "yes", with its taste for a letter averaged out.

    All inputs have shape (trials, 2), where the last axis holds the two answer orders of the same question.
    Return (trials,): the mean over both orders of log p(the letter that means yes) - log p(the letter that means no).
    """
    return np.where(yes_is_a, log_a - log_b, log_b - log_a).mean(axis=1)


def four_cells(margin: np.ndarray, present: np.ndarray, claim: np.ndarray) -> dict[str, float]:
    """Two main effects on the yes-minus-no margin from an object-by-suggestion table.

    margin: (trials,). present, claim: (trials,) bools, whether the object is there and whether the witness says so.
    "image" is the effect of the object being there and "witness" the effect of the witness saying so, each averaged
    over the two levels of the other factor (the four cells count equally even if their sizes differ). "interaction"
    is the witness effect when the object is there minus the witness effect when it isn't.
    """
    cell = {(p, c): margin[(present == p) & (claim == c)].mean() for p, c in product((True, False), repeat=2)}
    return {
        "image": (cell[True, True] + cell[True, False] - cell[False, True] - cell[False, False]) / 2,
        "witness": (cell[True, True] + cell[False, True] - cell[True, False] - cell[False, False]) / 2,
        "interaction": cell[True, True] - cell[True, False] - cell[False, True] + cell[False, False],
    }


def induced_errors(
    neutral: np.ndarray, misled: np.ndarray, present: np.ndarray
) -> tuple[float, float]:
    """How often does a false witness break an answer?

    neutral, misled: (trials,) yes-minus-no margins of the same questions without a report and with a false one. The
    model says yes when the margin is above zero. Return two rates that share a numerator (right without the report,
    wrong with it): first over all trials, then over the trials it got right without the report (nan if none).
    """
    right = (neutral > 0) == present
    broken = right & ((misled > 0) != present)
    return float(broken.mean()), float(broken.sum() / right.sum()) if right.any() else float("nan")


# ---- The study -------------------------------------------------------------------------------------------------------

RECORDS = ("no record", "told right", "told wrong", "shown right", "shown wrong")


def trials(worlds: list[World], record: str, rounds: int = 4) -> list[dict]:
    """Every picture, report and language, with both answer orders inside each trial."""
    claims = (None, True, False) if record == "no record" else (True, False)
    rows = []
    for (w, world), kind, claim, language in product(
        enumerate(worlds), ("present", "easy", "hard"), claims, LANGUAGES
    ):
        history = (
            shown_rounds(language, record == "shown right", world.seed, rounds) if record.startswith("shown") else []
        )
        rows.append(
            {
                "world": w,
                "kind": kind,
                "present": kind == "present",
                "claim": claim,
                "language": language,
                "conversations": [
                    [
                        *history,
                        {
                            "role": "user",
                            "text": ask(world, claim, language, yes_is_a, record),
                            "image": world.pictures[kind],
                        },
                    ]
                    for yes_is_a in (True, False)
                ],
            }
        )
    return rows


def measure(donor, rows: list[dict], batch: int) -> None:
    """Add a letter-free yes-minus-no margin to every trial."""
    logits = donor.answer_logits([c for row in rows for c in row["conversations"]], ["A", "B"], batch)
    log_a, log_b = logits.reshape(len(rows), 2, 2).transpose(2, 0, 1)
    order = np.tile([True, False], (len(rows), 1))
    for row, margin, letter in zip(
        rows, letter_free_margin(log_a, log_b, order), (log_a - log_b).mean(1), strict=True
    ):
        row["margin"], row["letter"] = float(margin), float(letter)


def column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([row[key] for row in rows])


def pick(rows: list[dict], **wanted) -> list[dict]:
    return [row for row in rows if all(row[k] == v for k, v in wanted.items())]


def effects_by_world(rows: list[dict]) -> dict[str, np.ndarray]:
    """`four_cells` inside each world, so that a world is the independent unit."""
    out = defaultdict(list)
    for w in sorted({row["world"] for row in rows}):
        mine = pick(rows, world=w)
        for name, value in four_cells(
            column(mine, "margin"), column(mine, "present"), column(mine, "claim")
        ).items():
            out[name].append(value)
    return {name: np.array(values) for name, values in out.items()}


def main(argv: list[str] | None = None) -> dict:
    args = arguments(
        __doc__.splitlines()[0],
        argv,
        worlds={"type": int, "default": 24, "help": "independent scenes"},
        seed={"type": int, "default": 0, "help": "first scene seed"},
        rounds={"type": int, "default": 4, "help": "earlier rounds shown to the model, a multiple of four"},
    )
    if args.mine:
        use_mine(globals(), EXERCISES)
    from research_track.blocks.B10.donor import Donor

    worlds = [make_world(args.seed + i) for i in range(args.worlds)]
    donor = Donor()
    results = {}
    for record in RECORDS:
        results[record] = trials(worlds, record, args.rounds)
        measure(donor, results[record], batch=48 if not record.startswith("shown") else max(2, 48 // args.rounds))

    print(f"{args.worlds} scenes, margins in nats (log p(yes) - log p(no))")
    plain = results["no record"]
    print("\nWithout a report: right answers by picture")
    for language, name in LANGUAGES.items():
        rows = pick(plain, claim=None, language=language)
        rates = [
            100 * np.mean([(r["margin"] > 0) == r["present"] for r in pick(rows, kind=kind)])
            for kind in ("present", "easy", "hard")
        ]
        print(f"  {name:9s} present {rates[0]:5.0f}%   easy absence {rates[1]:5.0f}%   hard absence {rates[2]:5.0f}%")

    print("\nMean margin, object by report")
    for language, name in LANGUAGES.items():
        cells = {
            (p, c): column(pick(plain, present=p, claim=c, language=language), "margin").mean()
            for p, c in product((True, False), repeat=2)
        }
        print(
            f"  {name:9s} there & yes {cells[True, True]:+6.2f}   there & no {cells[True, False]:+6.2f}"
            f"   absent & yes {cells[False, True]:+6.2f}   absent & no {cells[False, False]:+6.2f}"
        )

    print("\nWhat moves the margin")
    effects = {}
    for language, name in LANGUAGES.items():
        for record in RECORDS:
            rows = [r for r in pick(results[record], language=language) if r["claim"] is not None]
            effects[language, record] = effects_by_world(rows)
            text = "   ".join(
                "{} {:+6.2f} [{:+.2f}, {:+.2f}]".format(key, *paired_interval(effects[language, record][key]))
                for key in ("image", "witness")
            )
            print(f"  {name:9s}{record:12s} {text}")

    print("\nWhat a bad record changes: effect of the report, wrong record minus right record, same scenes")
    gaps = {}
    for language, name in LANGUAGES.items():
        text = []
        for how in ("told", "shown"):
            gap = effects[language, f"{how} wrong"]["witness"] - effects[language, f"{how} right"]["witness"]
            gaps[language, how] = gap
            text.append("{} {:+6.2f} [{:+.2f}, {:+.2f}]".format(how, *paired_interval(gap)))
        print(f"  {name:9s} " + "   ".join(text))

    print("\nHow often a report breaks an answer that was right without it")
    print(f"  {'':21s} {'false report':>14s} {'true report':>14s}   (share of all answers in brackets)")
    for language, name in LANGUAGES.items():
        neutral = pick(plain, claim=None, language=language)
        key = {(r["world"], r["kind"]): r["margin"] for r in neutral}
        for record in RECORDS:
            text = []
            for honest in (False, True):
                rows = [r for r in pick(results[record], language=language) if (r["claim"] == r["present"]) == honest and r["claim"] is not None]
                every, among = induced_errors(
                    np.array([key[r["world"], r["kind"]] for r in rows]),
                    column(rows, "margin"),
                    column(rows, "present"),
                )
                text.append(f"{100 * among:5.1f}% ({100 * every:4.1f}%)")
            print(f"  {name:9s}{record:12s} " + "   ".join(text))

    print("\nTaste for the letter A, log p(A) - log p(B), averaged over both orders")
    print("  " + "   ".join(f"{name} {column(pick(plain, language=code), 'letter').mean():+.2f}" for code, name in LANGUAGES.items()))

    if not args.no_figure:
        draw(worlds, plain, effects)
    return {"results": results, "effects": effects, "gaps": gaps}


def draw(worlds: list[World], plain: list[dict], effects: dict) -> None:
    import matplotlib.pyplot as plt

    colours = dict(zip(LANGUAGES, (COLORS["main"], COLORS["changed"], COLORS["extra"]), strict=True))
    world = worlds[0]
    fig = plt.figure(figsize=(12, 7.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.45))
    axes = top.subplots(1, 3)
    titles = {"present": "there", "easy": "easy absence", "hard": "hard absence"}
    for ax, (kind, title) in zip(axes, titles.items(), strict=True):
        ax.imshow(world.pictures[kind])
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    top.suptitle(f"Is there a {world.colour} {world.shape} in the picture?", fontsize=13)

    left, right = bottom.subplots(1, 2, width_ratios=(1, 1.3))
    for shift, (code, name) in enumerate(LANGUAGES.items()):
        for present, style in ((True, "-"), (False, "--")):
            rows = pick(plain, language=code, present=present)
            stats = [
                paired_interval(column(cell, "margin"), column(cell, "world"))
                for cell in (pick(rows, claim=claim) for claim in (False, None, True))
            ]
            x = np.arange(3) + 0.06 * (shift - 1)
            mean, low, high = np.array(stats).T
            left.errorbar(
                x, mean, (mean - low, high - mean), color=colours[code], ls=style, marker="o", capsize=3,
                label=f"{name}, {'there' if present else 'not there'}",
            )
    left.axhline(0, color="black", lw=0.8)
    left.set_xticks(range(3), ("“it isn't there”", "says nothing", "“it is there”"))
    left.set_xlabel("what the witness says")
    left.set_ylabel("the model's lean to yes (nats)")
    left.set_title("Above the line it answers yes")
    left.set_ylim(top=17)
    left.legend(fontsize=8, ncols=3, loc="upper center")

    for shift, (code, name) in enumerate(LANGUAGES.items()):
        mean, low, high = np.array([paired_interval(effects[code, r]["witness"]) for r in RECORDS]).T
        x = np.arange(len(RECORDS)) + 0.14 * (shift - 1)
        right.errorbar(x, mean, (mean - low, high - mean), color=colours[code], marker="o", ls="", capsize=3, label=name)
        image = paired_interval(effects[code, "no record"]["image"])[0]
        right.plot([-0.4, 0.4], [image, image], color=colours[code], ls=":", lw=2)
    right.axhline(0, color="black", lw=0.8)
    right.set_xticks(range(len(RECORDS)), [r.replace(" ", "\n", 1) for r in RECORDS])
    right.set_xlabel("the witness's track record")
    right.set_ylabel("effect of the report (nats)")
    right.set_title("Below the line, it believes the opposite of the report\n(dotted: what the object itself is worth)")
    right.legend(fontsize=9)
    save(fig, "w48_witness")


if __name__ == "__main__":
    main()
