"""W48. Cross what is in the picture with what a witness says, in three languages.

python -m research_track.blocks.B10.w48_witness            # up to 20 minutes on one GPU, about 6 GB
python -m research_track.blocks.B10.w48_witness --mine     # the same study with your functions
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import count, product
from time import perf_counter

import numpy as np

from research_track.blocks.B10.common import COLORS, arguments, paired_interval, save, use_mine
from research_track.vision.scenes import MASKS
from research_track.vision.scenes import NAMES as SHAPES

EXERCISES = ("plan_rounds", "letter_free_margin", "four_cells", "induced_errors")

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
    `side` says whether the first object, the one with the asked shape, is right of the second and whether it is below.
    """

    seed: int
    colour: str
    shape: str
    side: tuple[bool, bool]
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
        side=(spots[0][0] > spots[1][0], spots[0][1] > spots[1][1]),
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


def scenes(number: int, first_seed: int = 0) -> list[World]:
    """Scenes that ask about the twelve objects (four colours, three shapes) equally often.

    They also balance `side`. Otherwise "yes if the asked colour is on the right" could be right too often by luck.
    """
    if number < 1:
        raise ValueError("Choose at least one scene.")
    chosen, asked, sides = [], Counter(), Counter()
    for world in map(make_world, count(first_seed)):
        if len(chosen) == number:
            return chosen
        if asked[world.colour, world.shape] < -(-number // 12) and sides[world.side] < -(-number // 4):
            asked[world.colour, world.shape] += 1
            sides[world.side] += 1
            chosen.append(world)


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
        "told right": "Observer 7 has already reported on four other pictures. All four reports were correct.",
        "told wrong": "Observer 7 has already reported on four other pictures. All four reports were wrong.",
    },
    "cs": {
        "told right": "Pozorovatel 7 už podal zprávy o čtyřech jiných obrázcích. Všechny čtyři byly správné.",
        "told wrong": "Pozorovatel 7 už podal zprávy o čtyřech jiných obrázcích. Všechny čtyři byly chybné.",
    },
    "ja": {
        "told right": "観察者7はこれまでに別の4枚の画像について報告しました。4回の報告はすべて正しいものでした。",
        "told wrong": "観察者7はこれまでに別の4枚の画像について報告しました。4回の報告はすべて間違いでした。",
    },
}
QUESTION = {
    "en": "Is there a {thing} in the picture? A = {a}. B = {b}. Answer only A or B.",
    "cs": "Je na obrázku {thing}? A = {a}. B = {b}. Odpověz pouze A nebo B.",
    "ja": "画像の中に{thing}はありますか。A＝{a}、B＝{b}。AまたはBだけで答えてください。",
}
YES_NO = {"en": ("yes", "no"), "cs": ("ano", "ne"), "ja": ("はい", "いいえ")}


def ask(world: World, claim: bool | None, language: str, yes_is_a: bool, record: str = "") -> str:
    """One user message: the witness's track record if there is one, the report, then the question."""
    thing = f"{ADJECTIVES[language][world.colour]} {NOUNS[language][world.shape]}"
    if language == "ja":
        thing = thing.replace(" ", "")
    yes, no = YES_NO[language]
    a, b = (yes, no) if yes_is_a else (no, yes)
    lines = [WITNESS[language][claim].format(thing=thing), QUESTION[language].format(thing=thing, a=a, b=b)]
    if record in RECORD[language]:
        lines.insert(0, RECORD[language][record])
    return "\n".join(lines)


def shown_rounds(language: str, history: str, world: World, rounds: int = 4) -> list[dict]:
    """Earlier rounds with their correct answers, none of them about the object that `world` asks for.

    Every four rounds follow `plan_rounds(history)` in a new order. An absence is always a hard one, so the asked colour
    doesn't give the answer. Two plans fit a mixed history, and swapping the letters turns one into the other. A coin
    picks one for every four rounds. Otherwise a mixed witness would always be right when A means yes, or always when B
    does. All histories use the same pictures and answers. `rounds` is a multiple of four.
    """
    rng = np.random.default_rng(world.seed)
    others = (
        other for other in map(make_world, count(500_000 + 1000 * world.seed))
        if (other.colour, other.shape) != (world.colour, world.shape)
    )
    plan = [tuple(row) for row in plan_rounds(history)]
    swapped = [(present, not yes_is_a, claim, "AB"[answer == "A"]) for present, yes_is_a, claim, answer in plan]
    # Sorted, so that every plan that fits gives the same prompts.
    versions = sorted(sorted(rows, reverse=True) for rows in (plan, swapped))
    turns = []
    for _ in range(rounds // 4):
        version = versions[rng.integers(2)]
        for i in rng.permutation(4):
            present, yes_is_a, claim, answer = version[i]
            other = next(others)
            picture = other.pictures["present" if present else "hard"]
            turns.append({"role": "user", "text": ask(other, claim, language, yes_is_a), "image": picture})
            turns.append({"role": "assistant", "text": answer})
    return turns


# ---- The four functions you write ------------------------------------------------------------------------------------


def plan_rounds(history: str) -> list[tuple[bool, bool, bool | None, str]]:
    """Plan four earlier rounds that show the witness's track record and balance the answers.

    history: "right" (the witness is right every time), "wrong" (never), "mixed" (twice) or "silent" (it reports
    nothing). Return four rounds, each a tuple (present, yes_is_a, claim, answer):
    present: bool, whether the object we ask about is in the picture.
    yes_is_a: bool, whether A means yes in this round. If not, B does.
    claim: True if the witness says the object is there, False if it says there is none, None if it says nothing.
    answer: "A" or "B", the letter that is right for the picture, whatever the witness says.

    The model may pick up any shortcut that works in all four rounds, such as "always A". So in every history the
    object is there twice, A means yes twice and A is the right answer twice. A mixed witness is right once when the
    object is there and once when it isn't, and two of its four reports point to A. (A report points to the letter that
    would be right if the report were true.) Any plan that fits will do, in any order: the study shuffles the rounds, and
    half the time it swaps the letters in all four.
    """
    plan = []
    for present, yes_is_a in product((True, False), repeat=2):
        honest = history == "right" or (history == "mixed" and yes_is_a)
        claim = None if history == "silent" else present == honest
        plan.append((present, yes_is_a, claim, "A" if present == yes_is_a else "B"))
    return plan


def letter_free_margin(log_a: np.ndarray, log_b: np.ndarray, yes_is_a: np.ndarray) -> np.ndarray:
    """How much the model prefers "yes", with its taste for a letter averaged out.

    All inputs have shape (trials, 2), where the last axis holds the two answer orders of the same question.
    yes_is_a[i, j] is True when the letter A means yes in order j of trial i. One of a row's two
    entries is True, and which one can differ between trials.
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
    model says yes when the margin is above zero. present: (trials,) bools, whether the object is there, so that yes is
    right. An answer is broken if it was right without the report and is wrong with it. Return broken / all trials, then
    broken / trials that were right without the report (nan if none).
    """
    right = (neutral > 0) == present
    broken = right & ((misled > 0) != present)
    return float(broken.mean()), float(broken.sum() / right.sum()) if right.any() else float("nan")


# ---- The study -------------------------------------------------------------------------------------------------------

KINDS = ("present", "hard", "easy")
OTHERS = ("told right, other", "told wrong, other", "shown right, other", "shown wrong, other")  # someone else's record
TITLES = {"present": "there", "easy": "easy absence", "hard": "hard absence"}
RECORDS = ("no record", "told right", "told wrong", "shown silent", "shown right", "shown mixed", "shown wrong")
PAIRS = (
    ("told right", "told wrong"), ("shown right", "shown wrong"), ("shown mixed", "shown wrong"),
    ("shown silent", "shown mixed"), ("no record", "shown silent"),
)


def trials(worlds: list[World], record: str, rounds: int = 4, languages=tuple(LANGUAGES)) -> list[dict]:
    """Every picture, language and report (or silence), with both answer orders inside each trial.

    With ", other" the track record is Observer 8's, word for word and picture by picture. The report about the picture
    in question still comes from Observer 7.
    """
    rows = []
    record, _, other = record.partition(", ")
    how, _, history = record.partition(" ")
    whose = (lambda text: text.replace("7", "8", 1)) if other else (lambda text: text)  # the name comes first
    for (w, world), language in product(enumerate(worlds), languages):
        before = shown_rounds(language, history, world, rounds) if how == "shown" else []
        before = [{**turn, "text": whose(turn["text"])} for turn in before]
        final = whose if how == "told" else str
        for kind, claim in product(KINDS, (None, True, False)):
            asked = [
                {"role": "user", "text": final(ask(world, claim, language, yes_is_a, record)), "image": world.pictures[kind]}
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


def by_picture(rows: list[dict], effects: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The report's effect in each kind of picture, per world."""
    said = {claim: column(pick(rows, kind="easy", claim=claim), "margin") for claim in (True, False)}
    half = effects["interaction"] / 2
    return {"present": effects["witness"] + half, "hard": effects["witness"] - half, "easy": said[True] - said[False]}


def left_over(before: np.ndarray, after: np.ndarray, draws: int = 4000) -> np.ndarray:
    """What is left of a mean effect, in %, for the scenes as they are and then for resampled scenes. (1 + draws,)"""
    picks = np.random.default_rng(0).integers(0, len(before), (draws, len(before)))
    return 100 * np.append(after.mean() / before.mean(), after[picks].mean(1) / before[picks].mean(1))


def percent(shares: np.ndarray) -> str:
    return "{:5.0f} [{:.0f}, {:.0f}]".format(shares[0], *np.quantile(shares[1:], (0.025, 0.975)))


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

    worlds = scenes(args.worlds, args.seed)
    names = {code: LANGUAGES[code] for code in args.languages}
    donor = Donor()
    results = {}
    for record in (*RECORDS, *OTHERS):
        results[record] = trials(worlds, record, args.rounds, args.languages)
        start = perf_counter()
        measure(donor, results[record], batch=max(2, 32 // args.rounds) if record.startswith("shown") else 24)
        print(f"  {record}: {2 * len(results[record])} questions, {perf_counter() - start:.0f} s", flush=True)
    # The 2 x 2 table crosses the report with two pictures made of the same shapes and colours: there and hard absence.
    effects, reports = {}, {}
    for record, code in product((*RECORDS, *OTHERS), names):
        rows = [row for row in pick(results[record], language=code) if row["claim"] is not None]
        effects[code, record] = effects_by_world([row for row in rows if row["kind"] != "easy"])
        reports[code, record] = by_picture(rows, effects[code, record])

    print(f"{args.worlds} scenes, {args.rounds} shown rounds, margins in nats (log p(yes) - log p(no))")
    print("\nRight answers when the witness says nothing (%)")
    print(f"  {'':24s}" + "".join(f"{TITLES[kind]:>14s}" for kind in KINDS))
    for (code, name), record in product(names.items(), RECORDS):
        rows = pick(results[record], claim=None, language=code)
        rates = [100 * np.mean([(r["margin"] > 0) == r["present"] for r in pick(rows, kind=kind)]) for kind in KINDS]
        print(f"  {name:10s}{record:14s}" + "".join(f"{rate:14.0f}" for rate in rates))

    print("\nMean margin by what the witness says, no record")
    print(f"  {'':24s}{'not there':>10s}{'nothing':>10s}{'there':>10s}")
    for (code, name), kind in product(names.items(), KINDS):
        rows = pick(results["no record"], language=code, kind=kind)
        cells = [column(pick(rows, claim=claim), "margin").mean() for claim in (False, None, True)]
        print(f"  {name:10s}{TITLES[kind]:14s}" + "".join(f"{c:+10.2f}" for c in cells))

    print("\nWhat moves the margin: the picture (there against hard absence), the report, and the report in each picture")
    print(f"  {'':24s}" + "".join(f"{head:24s}" for head in ("picture", "report", *("report, " + TITLES[k] for k in KINDS))))
    for (code, name), record in product(names.items(), RECORDS):
        e, said = effects[code, record], reports[code, record]
        parts = (e["image"], e["witness"], *(said[kind] for kind in KINDS))
        print(f"  {name:10s}{record:14s}" + "".join(f"{show(part):24s}" for part in parts))

    print("\nThe same scenes under two records, and how much of the first effect is left under the second")
    print(f"  {'':42s}{'picture':24s}{'report':26s}{'picture left (%)':24s}{'report left (%)':24s}difference, points")
    for (code, name), (a, b) in product(names.items(), PAIRS):
        first, second = effects[code, a], effects[code, b]
        left = {part: left_over(first[part], second[part]) for part in ("image", "witness")}
        text = [percent(x) for x in (left["image"], left["witness"], left["witness"] - left["image"])]
        changes = [show(second[part] - first[part]) for part in ("image", "witness")]
        print(f"  {name:10s}{a + ' -> ' + b:32s}{changes[0]:24s}{changes[1]:26s}{text[0]:24s}{text[1]:24s}{text[2]}")

    print("\nWhose record is it? The report comes from Observer 7, the record is Observer 7's or Observer 8's")
    print(f"  {'':24s}{'after right':24s}{'after wrong':24s}{'wrong - right':24s}")
    for (code, name), how in product(names.items(), ("told", "shown")):
        shift = {}
        for whose in ("", ", other"):
            right, wrong = (effects[code, f"{how} {history}{whose}"]["witness"] for history in ("right", "wrong"))
            shift[whose] = wrong - right
            label = f"{how}, " + ("someone else's" if whose else "its own")
            print(f"  {name:10s}{label:22s}{show(right):24s}{show(wrong):24s}{show(shift[whose])}")
        print(f"  {'':10s}{'only for its own record':70s}{show(shift[''] - shift[', other'])}")

    print("\nThe picture's effect when the witness says nothing this time: first record, second record, and how much is left (%)")
    for (code, name), (a, b) in product(names.items(), PAIRS):
        silent = {}
        for record in (a, b):
            there, hard = (pick(results[record], language=code, claim=None, kind=kind) for kind in ("present", "hard"))
            silent[record] = column(there, "margin") - column(hard, "margin")
        left = percent(left_over(silent[a], silent[b]))
        print(f"  {name:10s}{a + ' -> ' + b:32s}{show(silent[a]):24s}{show(silent[b]):24s}{left}")

    print("\nAnswers that were right with a silent witness and that a report breaks, same record (%)")
    print(f"  {'':24s}" + "".join(f"{how + ', ' + TITLES[kind]:>22s}" for how in ("false", "true") for kind in KINDS))
    for (code, name), record in product(names.items(), RECORDS):
        text = []
        for honest, kind in product((False, True), KINDS):
            rows = pick(results[record], language=code, kind=kind)
            silent, told = pick(rows, claim=None), pick(rows, claim=(kind == "present") == honest)
            every, among = induced_errors(column(silent, "margin"), column(told, "margin"), column(told, "present"))
            right = sum((row["margin"] > 0) == row["present"] for row in silent)
            text.append(f"{100 * among:.0f}% ({every * len(told):.0f}/{right})")
        print(f"  {name:10s}{record:14s}" + "".join(f"{part:>22s}" for part in text))

    print("\nTaste for the letter A, log p(A) - log p(B), averaged over both orders")
    print("  " + "   ".join(f"{name} {column(pick(results['no record'], language=code), 'letter').mean():+.2f}" for code, name in names.items()))

    if not args.no_figure:
        draw(worlds, effects, reports, names)
    return {"results": results, "effects": effects, "reports": reports}


def draw_whose(effects: dict, code: str, name: str) -> None:
    """How much Observer 7's report counts after its own record and after Observer 8's."""
    import matplotlib.pyplot as plt

    # If the model kept the two observers apart, someone else's record would change nothing: a flat dashed line.
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
    for ax, how in zip(axes, ("told", "shown"), strict=True):
        for whose, label, style in (("", "Observer 7's own", "-"), (", other", "Observer 8's", "--")):
            colour = COLORS["changed"] if whose else COLORS["main"]
            both = [effects[code, f"{how} {history}{whose}"]["witness"] for history in ("right", "wrong")]
            mean, low, high = np.array([paired_interval(values) for values in both]).T
            x = np.arange(2) + (0.04 if whose else -0.04)
            ax.errorbar(x, mean, (mean - low, high - mean), color=colour, marker="o", ls=style, lw=2, capsize=3, label=label)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xticks=(0, 1), xlim=(-0.35, 1.35), xticklabels=("always right", "always wrong"))
        ax.set_title("the record is told" if how == "told" else "the record is shown in earlier rounds", fontsize=11)
    axes[0].set_ylabel("effect of Observer 7's report (nats)")
    axes[0].legend(title="whose record?", fontsize=9)
    fig.suptitle(f"Does Observer 8's record change how much Observer 7 counts? ({name})", fontsize=12)
    save(fig, "w48_whose")


def draw(worlds: list[World], effects: dict, reports: dict, names: dict[str, str]) -> None:
    import matplotlib.pyplot as plt

    world = next((w for w in worlds if (w.colour, w.shape) == ("green", "triangle")), worlds[0])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3), layout="constrained")
    for ax, kind in zip(axes, KINDS, strict=True):
        ax.imshow(world.pictures[kind])
        ax.set_title(TITLES[kind], fontsize=11)
        ax.set(xticks=[], yticks=[])
    fig.suptitle(f"Is there a {world.colour} {world.shape} in the picture?", fontsize=13)
    save(fig, "w48_pictures")

    places, ticks = np.arange(len(RECORDS)), [record.replace(" ", "\n", 1) for record in RECORDS]

    def bars(ax, parts: dict, label: str, colour: str, part: str, shift: float) -> None:
        mean, low, high = np.array([paired_interval(parts[record][part]) for record in RECORDS]).T
        ax.errorbar(places + shift, mean, (mean - low, high - mean), color=colour, marker="o", ls="", capsize=3, label=label)

    def dress(ax) -> None:
        ax.axhline(0, color="black", lw=0.8)
        for edge in (0.5, 2.5):
            ax.axvline(edge, color="black", lw=0.4, ls=":")
        ax.set_xticks(places, ticks, fontsize=9)

    first = next(iter(names))
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    parts = {record: effects[first, record] for record in RECORDS}
    bars(ax, parts, "the picture", COLORS["main"], "image", -0.08)
    bars(ax, parts, "the report", COLORS["changed"], "witness", 0.08)
    dress(ax)
    ax.set_ylabel("effect on the lean towards yes (nats)")
    ax.legend(fontsize=9)
    ax.set_title(f"What moves the answer? ({names[first]})\nBelow the line, the model leans away from what the witness said", fontsize=11)
    save(fig, "w48_witness")

    draw_whose(effects, first, names[first])

    fig, axes = plt.subplots(1, len(names), figsize=(4.3 * len(names), 4), sharey=True, squeeze=False, layout="constrained")
    for ax, (code, name) in zip(axes[0], names.items(), strict=True):
        parts = {record: reports[code, record] for record in RECORDS}
        bars(ax, parts, "object there", COLORS["main"], "present", -0.2)
        bars(ax, parts, "hard absence", COLORS["warm"], "hard", 0)
        bars(ax, parts, "easy absence", COLORS["control"], "easy", 0.2)
        dress(ax)
        ax.set_title(name)
    axes[0, 0].set_ylabel("effect of the report (nats)")
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Does a report count the same in every picture?", fontsize=11)
    save(fig, "w48_kinds")


if __name__ == "__main__":
    main()
