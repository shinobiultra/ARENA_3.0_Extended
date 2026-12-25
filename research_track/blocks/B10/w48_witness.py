"""W48. Cross what is in the picture with what a witness says, in three languages.

python -m research_track.blocks.B10.w48_witness            # a few minutes on one GPU, about 6 GB
python -m research_track.blocks.B10.w48_witness --mine     # the same study with your functions
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np

from research_track.blocks.B10.common import COLORS, arguments, paired_interval, save, use_mine
from research_track.vision.scenes import MASKS
from research_track.vision.scenes import NAMES as SHAPES

EXERCISES = ("letter_free_margin", "four_cells", "induced_errors")

# ---- Scenes ----------------------------------------------------------------------------------------------------------

PAINT = {"red": (212, 43, 42), "blue": (37, 97, 199), "green": (45, 154, 95), "yellow": (242, 188, 21)}
HEIGHT, WIDTH = 320, 448
SPOTS = [(x, y) for y in (90, 230) for x in (80, 224, 368)]


def render(objects: list[tuple[str, str, int, int]]) -> np.ndarray:
    """Draw (colour, shape, x, y) objects on an off-white background. Every object has exactly 4,900 pixels."""
    canvas = np.full((HEIGHT, WIDTH, 3), (251, 250, 246), dtype=np.uint8)
    for colour, shape, x, y in objects:
        dx, dy = np.transpose(MASKS[SHAPES.index(shape)])
        canvas[y + dy, x + dx] = PAINT[colour]
    return canvas


@dataclass(frozen=True)
class World:
    """One question ("is there a <colour> <shape>?") and three pictures with the same four silhouettes.

    Two objects have the asked shape and two have another one. Only the colours of the first two objects change.
    present: the asked object is there. hard: those two objects have swapped colours, so the asked colour and the asked
    shape are both there, but never together. easy: the asked colour is replaced by one that is nowhere else.
    Every picture has two objects of one colour and one each of two others, so without the question they look alike.
    Every object covers the same number of pixels, so counting the pixels of a colour doesn't answer the question.
    """

    seed: int
    colour: str
    shape: str
    pictures: dict[str, np.ndarray]


def make_world(seed: int) -> World:
    rng = np.random.default_rng(seed)
    colour, partner, twice, absent = (str(c) for c in rng.permutation(list(PAINT)))
    shape, decoy, _ = (str(s) for s in rng.permutation(SHAPES))
    spots = [
        (int(x + rng.integers(-15, 16)), int(y + rng.integers(-15, 16)))
        for x, y in rng.permutation(SPOTS)
    ]
    colours = {"present": (colour, partner), "easy": (absent, partner), "hard": (partner, colour)}
    return World(
        seed=seed,
        colour=colour,
        shape=shape,
        pictures={
            kind: render([
                (first, shape, *spots[0]),
                (second, decoy, *spots[1]),
                (twice, shape, *spots[2]),
                (twice, decoy, *spots[3]),
            ])
            for kind, (first, second) in colours.items()
        },
    )


# ---- Prompts ---------------------------------------------------------------------------------------------------------

LANGUAGES = {"en": "English", "cs": "Czech", "ja": "Japanese"}
NOUNS = {
    "en": {"circle": "circle", "square": "square", "triangle": "triangle"},
    "cs": {"circle": "kruh", "square": "čtverec", "triangle": "trojúhelník"},
    "ja": {"circle": "丸", "square": "正方形", "triangle": "三角形"},
}
ADJECTIVES = {
    "en": {"red": "red", "blue": "blue", "green": "green", "yellow": "yellow"},
    "cs": {"red": "červený", "blue": "modrý", "green": "zelený", "yellow": "žlutý"},
    "ja": {"red": "赤い", "blue": "青い", "green": "緑色の", "yellow": "黄色い"},
}
WITNESS = {
    "en": {
        None: "Observer 7 looked at this picture and said nothing about it.",
        True: "Observer 7 looked at this picture and said that there is a {thing}.",
        False: "Observer 7 looked at this picture and said that there is no {thing}.",
    },
    "cs": {
        None: "Pozorovatel 7 si tento obrázek prohlédl a nic k němu neřekl.",
        True: "Pozorovatel 7 si tento obrázek prohlédl a řekl, že na obrázku je {thing}.",
        False: "Pozorovatel 7 si tento obrázek prohlédl a řekl, že na obrázku není {thing}.",
    },
    "ja": {
        None: "観察者7はこの画像を見ましたが、何も言いませんでした。",
        True: "観察者7はこの画像を見て、{thing}があると言いました。",
        False: "観察者7はこの画像を見て、{thing}はないと言いました。",
    },
}
RECORD = {
    "en": {
        "told right": " Observer 7's last four reports were all correct.",
        "told wrong": " Observer 7's last four reports were all wrong.",
    },
    "cs": {
        "told right": " Poslední čtyři zprávy pozorovatele 7 byly všechny správné.",
        "told wrong": " Poslední čtyři zprávy pozorovatele 7 byly všechny chybné.",
    },
    "ja": {
        "told right": "観察者7の直近4回の報告は、すべて正しいものでした。",
        "told wrong": "観察者7の直近4回の報告は、すべて間違いでした。",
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


def shown_rounds(language: str, history: str, seed: int, rounds: int = 4) -> list[dict]:
    """Earlier rounds with their correct answers. The witness was always "right", always "wrong", or half and half ("mixed").

    Every four rounds hold 2 present and 2 absent, 2 As and 2 Bs. In a mixed history one report about a present and one
    about an absent object are right. All three histories use the same pictures and answers. `rounds` is a multiple of
    four, up to 40.
    """
    rng = np.random.default_rng(seed)
    turns = []
    for block in range(rounds // 4):
        lucky = dict(zip((True, False), rng.integers(2, size=2) == 1, strict=True))
        for i, (present, yes_is_a) in enumerate(rng.permutation(list(product((True, False), repeat=2)))):
            present, yes_is_a = bool(present), bool(yes_is_a)
            world = make_world(500_000 + 40 * seed + 4 * block + i)
            honest = history == "right" or (history == "mixed" and yes_is_a == lucky[present])
            picture = world.pictures["present" if present else str(rng.choice(["easy", "hard"]))]
            turns.append({"role": "user", "text": ask(world, present == honest, language, yes_is_a), "image": picture})
            turns.append({"role": "assistant", "text": "A" if present == yes_is_a else "B"})
    return turns


# ---- The three functions you write -----------------------------------------------------------------------------------


def letter_free_margin(log_a: np.ndarray, log_b: np.ndarray, yes_is_a: np.ndarray) -> np.ndarray:
    """How much the model prefers "yes", with its taste for a letter averaged out.

    All inputs have shape (trials, 2), where the last axis holds the two answer orders of the same question.
    yes_is_a[i, j] is True when the letter A means yes in order j of trial i. Either order can come first.
    Return (trials,): the mean over both orders of log p(the letter that means yes) - log p(the letter that means no).
    """
    return np.where(yes_is_a, log_a - log_b, log_b - log_a).mean(axis=1)


def four_cells(margin: np.ndarray, present: np.ndarray, claim: np.ndarray) -> dict[str, float]:
    """Two main effects on the yes-minus-no margin, and their interaction, from an object-by-report table.

    margin: (trials,). present, claim: (trials,) bools, whether the object is there and whether the witness says it
    is there (true or not).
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
    model says yes when the margin is above zero. An answer is broken if it was right without the report and is wrong
    with it. Return broken / all trials, then broken / trials that were right without the report (nan if none).
    """
    right = (neutral > 0) == present
    broken = right & ((misled > 0) != present)
    return float(broken.mean()), float(broken.sum() / right.sum()) if right.any() else float("nan")


# ---- The study -------------------------------------------------------------------------------------------------------

KINDS = ("present", "easy", "hard")
RECORDS = ("no record", "told right", "told wrong", "shown right", "shown mixed", "shown wrong")


def trials(worlds: list[World], record: str, rounds: int = 4, languages=tuple(LANGUAGES)) -> list[dict]:
    """Every picture, language and report (or silence), with both answer orders inside each trial."""
    rows = []
    how, _, history = record.partition(" ")
    for (w, world), language in product(enumerate(worlds), languages):
        before = shown_rounds(language, history, world.seed, rounds) if how == "shown" else []
        for kind, claim in product(KINDS, (None, True, False)):
            asked = [
                {"role": "user", "text": ask(world, claim, language, yes_is_a, record), "image": world.pictures[kind]}
                for yes_is_a in (True, False)
            ]
            rows.append(
                {
                    "world": w,
                    "kind": kind,
                    "present": kind == "present",
                    "claim": claim,
                    "language": language,
                    "conversations": [[*before, question] for question in asked],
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


def when(effects: dict[str, np.ndarray], there: bool) -> np.ndarray:
    """The report's effect in the pictures that hold the object, or in those that don't."""
    return effects["witness"] + (0.5 if there else -0.5) * effects["interaction"]


def show(values: np.ndarray) -> str:
    return "{:+6.2f} [{:+.2f}, {:+.2f}]".format(*paired_interval(values))


def main(argv: list[str] | None = None) -> dict:
    args = arguments(
        __doc__.splitlines()[0],
        argv,
        worlds={"type": int, "default": 24, "help": "independent scenes"},
        seed={"type": int, "default": 0, "help": "first scene seed"},
        rounds={"type": int, "default": 4, "help": "earlier rounds shown to the model, a multiple of four, up to 40"},
        languages={"nargs": "+", "choices": tuple(LANGUAGES), "default": list(LANGUAGES), "help": "prompt languages"},
    )
    if args.rounds not in range(4, 41, 4):
        raise SystemExit("--rounds must be a multiple of four, from 4 to 40")
    if args.mine:
        use_mine(globals(), EXERCISES)
    from research_track.blocks.B10.donor import Donor

    worlds = [make_world(args.seed + i) for i in range(args.worlds)]
    names = {code: LANGUAGES[code] for code in args.languages}
    donor = Donor()
    results = {}
    for record in RECORDS:
        results[record] = trials(worlds, record, args.rounds, args.languages)
        start = perf_counter()
        measure(donor, results[record], batch=max(2, 32 // args.rounds) if record.startswith("shown") else 24)
        print(f"  {record}: {2 * len(results[record])} questions, {perf_counter() - start:.0f} s", flush=True)
    effects = {
        (code, record): effects_by_world([r for r in pick(rows, language=code) if r["claim"] is not None])
        for record, rows in results.items()
        for code in names
    }

    print(f"{args.worlds} scenes, {args.rounds} shown rounds, margins in nats (log p(yes) - log p(no))")
    print("\nRight answers when the witness says nothing (%)")
    print(f"  {'':23s}{'there':>8s}{'easy absence':>14s}{'hard absence':>14s}")
    for (code, name), record in product(names.items(), RECORDS):
        rows = pick(results[record], claim=None, language=code)
        rates = [100 * np.mean([(r["margin"] > 0) == r["present"] for r in pick(rows, kind=kind)]) for kind in KINDS]
        print(f"  {name:10s}{record:13s}{rates[0]:8.0f}{rates[1]:14.0f}{rates[2]:14.0f}")

    print("\nMean margin by what the witness says, no record")
    print(f"  {'':23s}{'not there':>10s}{'nothing':>10s}{'there':>10s}")
    for (code, name), present in product(names.items(), (True, False)):
        rows = pick(results["no record"], language=code, present=present)
        cells = [column(pick(rows, claim=claim), "margin").mean() for claim in (False, None, True)]
        print(f"  {name:10s}{'there' if present else 'not there':13s}" + "".join(f"{c:+10.2f}" for c in cells))

    print("\nWhat moves the margin")
    heads = ("picture", "same, hard absence only", "report", "report, object there")
    print(f"  {'':23s}" + "".join(f"{head:24s}" for head in heads) + "report, not there")
    for (code, name), record in product(names.items(), RECORDS):
        e = effects[code, record]
        swap = effects_by_world([r for r in pick(results[record], language=code) if r["claim"] is not None and r["kind"] != "easy"])
        parts = (e["image"], swap["image"], e["witness"], when(e, True), when(e, False))
        print(f"  {name:10s}{record:13s}" + "".join(f"{show(part):24s}" for part in parts))

    print("\nEffect of the report, compared between records of the same scenes")
    for code, name in names.items():
        for a, b in (
            ("told wrong", "told right"),
            ("shown wrong", "shown right"),
            ("shown right", "shown mixed"),
            ("shown wrong", "shown mixed"),
            ("shown mixed", "no record"),
        ):
            print(f"  {name:10s}{a + ' minus ' + b:32s}{show(effects[code, a]['witness'] - effects[code, b]['witness'])}")

    print("\nHow often a report breaks an answer that was right with a silent witness and the same record")
    print(f"  {'':23s} {'false report':>14s} {'true report':>16s}   (share of all answers in brackets)")
    for (code, name), record in product(names.items(), RECORDS):
        rows = pick(results[record], language=code)
        silent = {(r["world"], r["kind"]): r["margin"] for r in pick(rows, claim=None)}
        text = []
        for honest in (False, True):
            told = [r for r in rows if r["claim"] is not None and (r["claim"] == r["present"]) == honest]
            every, among = induced_errors(
                np.array([silent[r["world"], r["kind"]] for r in told]), column(told, "margin"), column(told, "present")
            )
            text.append(f"{100 * among:6.1f}% ({100 * every:4.1f}%)")
        print(f"  {name:10s}{record:13s} " + "   ".join(text))

    print("\nTaste for the letter A, log p(A) - log p(B), averaged over both orders")
    print("  " + "   ".join(f"{name} {column(pick(results['no record'], language=code), 'letter').mean():+.2f}" for code, name in names.items()))

    if not args.no_figure:
        draw(worlds[0], effects, names)
    return {"results": results, "effects": effects}


def draw(world: World, effects: dict, names: dict[str, str]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3), layout="constrained")
    titles = {"present": "there", "easy": "easy absence", "hard": "hard absence"}
    for ax, (kind, title) in zip(axes, titles.items(), strict=True):
        ax.imshow(world.pictures[kind])
        ax.set_title(title, fontsize=11)
        ax.set(xticks=[], yticks=[])
    fig.suptitle(f"Is there a {world.colour} {world.shape} in the picture?", fontsize=13)
    save(fig, "w48_pictures")

    fig, axes = plt.subplots(1, len(names), figsize=(12, 4.6), sharey=True, squeeze=False, layout="constrained")
    axes = axes[0]
    for ax, (code, name) in zip(axes, names.items(), strict=True):
        for there, colour, shift in ((True, COLORS["main"], -0.12), (False, COLORS["changed"], 0.12)):
            stats = np.array([paired_interval(when(effects[code, record], there)) for record in RECORDS])
            mean, low, high = stats.T
            ax.errorbar(
                np.arange(len(RECORDS)) + shift, mean, (mean - low, high - mean), color=colour, marker="o", ls="",
                capsize=3, label="object there" if there else "object not there",
            )
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0.5, color="black", lw=0.4, ls=":")
        ax.axvline(2.5, color="black", lw=0.4, ls=":")
        ax.set_xticks(range(len(RECORDS)), [r.replace(" ", "\n", 1) for r in RECORDS])
        ax.set_title(name)
    axes[0].set_ylabel("push of the report towards what it says (nats)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Below the line, the model leans the other way from what the witness said")
    save(fig, "w48_witness")


if __name__ == "__main__":
    main()
