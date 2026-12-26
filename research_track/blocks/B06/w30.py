"""W30: can a reader that may say "unknown" be trusted when it does answer?

The reader now trains on sentences that leave something out. We choose a confidence threshold on
one set of sentences, freeze it, and count wrong answers on sentences with other endings. Then we
ask which cue the reader used, next to a rule that only counts tokens.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import vector_reader as vr
from .w29 import WHERE, percent

RISK = 0.10
STEPS, SENTENCES, TESTED = 250, 2000, 240
CHOSEN_ON = 480  # sentences per ending. With half as many, the promise often breaks by luck.
# The words between the last noun and the full stop. We also move the new ones to the front.
CALIBRATED = ("", " again", " too", " today")
NEW = (" on Monday", " in the morning", " in the rain", " for her sister", " by accident")
VARIED = (" again", " on Monday", " last week", " for a friend")
# Every training sentence without a place has five tokens and ends with the thing.
# The first two groups here have five tokens too. The last one ends with the thing but is longer.
OTHERS = {
    "Emma visited the office.": (" {person} visited the {place}.",),
    "Emma fell by accident.": (" {person} fell by accident.", " {person} won by accident."),
    "Emma never really left the drink.": (" {person} never really {verb} the {thing}.",),
}


def choose_threshold(confidence: Tensor, correct: Tensor, answered: Tensor, risk: float) -> float:
    """Return the lowest confidence of an answer that keeps the promise when used as a threshold.

    An answer is given when `answered` is true and its confidence is at least the threshold.
    The promise is that at most `risk` of the given answers are wrong. "unknown" is not an answer.
    If no threshold keeps the promise, return infinity.
    """
    best = float("inf")
    for threshold in confidence[answered].tolist():
        given = answered & (confidence >= threshold)
        if (~correct[given]).float().mean() <= risk:
            best = min(best, threshold)
    return best


Choose = Callable[[Tensor, Tensor, Tensor, float], float]


def training_rows(endings: Sequence[str] = ()) -> list[tuple[str, list[str]]]:
    """Sentences and answers. Four in ten leave a fact out, and its answer is "unknown"."""
    shape, extra = random.Random(100), random.Random(101)
    shorter = (vr.NO_PLACE, vr.NO_PLACE, vr.NO_PERSON, vr.NO_THING)
    rows = []
    for fact in vr.draw_facts(SENTENCES, seed=100):
        template = shape.choice(shorter) if shape.random() < 0.4 else vr.FULL
        add = endings and extra.random() < 0.5 and "{verb}" in template
        ending = extra.choice(endings) if add else ""
        rows.append((vr.write(template, [fact], ending)[0], vr.answers(template, fact)))
    return rows


@dataclass
class Panel:
    """What a reader says to "where" for some sentences."""

    texts: list[str]
    truth: list[str]
    said: list[str]
    confidence: Tensor

    @property
    def answered(self) -> Tensor:
        return torch.tensor([word != vr.UNKNOWN for word in self.said])

    @property
    def correct(self) -> Tensor:
        """The reader said what it should have said. That includes a right "unknown"."""
        return torch.tensor([a == b for a, b in zip(self.said, self.truth, strict=True)])

    @property
    def named(self) -> Tensor:
        return torch.tensor([word != vr.UNKNOWN for word in self.truth])


def sentences(
    extra: str, part: str, count: int = TESTED, front: bool = False
) -> tuple[list[str], list[str]]:
    """Sentences with some extra words and the place each names. Half of them name none.

    The extra words go before the full stop or, with `front`, before the person.
    """
    facts = vr.draw_facts(count, seed=11, part=part)
    named, unnamed = facts[: count // 2], facts[count // 2 :]
    ending = "" if front else extra
    texts = vr.write(vr.FULL, named, ending) + vr.write(vr.NO_PLACE, unnamed, ending)
    if front:
        texts = [f" {extra[1].upper()}{extra[2:]},{text}" for text in texts]
    return texts, [fact["place"] for fact in named] + [vr.UNKNOWN] * len(unnamed)


def five_tokens(texts: Sequence[str]) -> Tensor:
    """A rule that never reads a word: five tokens means that no place is named."""
    tokenizer, _ = core.load()
    return torch.tensor([len(tokenizer(text).input_ids) == 5 for text in texts])


def pool(panels: Sequence[Panel]) -> Panel:
    return Panel(
        [text for panel in panels for text in panel.texts],
        [word for panel in panels for word in panel.truth],
        [word for panel in panels for word in panel.said],
        torch.cat([panel.confidence for panel in panels]),
    )


def share(hits: Tensor) -> dict:
    """A rate with its interval, or None when there is nothing to count."""
    count = len(hits)
    if not count:
        return {"rate": None, "interval": None, "n": 0}
    hit = int(hits.sum())
    return {"rate": hit / count, "interval": core.wilson(hit, count), "n": count}


def pooled_interval(
    hits: Tensor, eligible: Tensor, endings: int, draws: int = 4000
) -> list[float] | None:
    """Resample each base sentence with all its endings. Ignore draws with no eligible rows."""
    counts = (hits & eligible, eligible)
    hits, eligible = (x.reshape(endings, -1).sum(0).double() for x in counts)
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(eligible), (draws, len(eligible)), generator=generator)
    denominators = eligible[picks].sum(1)
    valid = denominators > 0
    if not valid.any():
        return None
    rates = hits[picks].sum(1)[valid] / denominators[valid]
    return rates.quantile(torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()


def judge(panel: Panel, threshold: float, endings: int = 1) -> dict:
    """Count what one reader says. A pooled panel holds the same sentences once per ending."""
    given = panel.answered & (panel.confidence >= threshold)
    unnamed = [
        (word, value)
        for word, value, named in zip(
            panel.said, panel.confidence.tolist(), panel.named.tolist(), strict=True
        )
        if not named
    ]
    favorite, times = Counter(word for word, _ in unnamed).most_common(1)[0]

    def measured(hits: Tensor, eligible: Tensor) -> dict:
        row = share(hits[eligible])
        if endings > 1 and row["n"]:
            row["interval"] = pooled_interval(hits, eligible, endings)
        return row

    return {
        "unknown, no place named": measured(~panel.answered, ~panel.named),
        "five tokens, no place named": measured(five_tokens(panel.texts), ~panel.named),
        "right, place named": measured(panel.correct, panel.named),
        "wrong above the threshold": measured(~panel.correct, given),
        "sentences": len(panel.said),
        "favorite, no place named": {
            "word": favorite,
            "rate": times / len(unnamed),
            "confidence": sum(value for word, value in unnamed if word == favorite) / times,
        },
    }


@cache
def trained(seed: int, endings: tuple[str, ...]) -> vr.Reader:
    """A reader that may say "unknown". We train each one once."""
    return vr.train(training_rows(endings), STEPS, seed)


class Study:
    """One trained reader, with a threshold chosen once."""

    def __init__(self, choose_threshold: Choose, seed: int, endings: tuple[str, ...] = ()) -> None:
        self.reader = trained(seed, endings)
        self.prompts = vr.Prompts(list(vr.QUESTIONS.values()))
        self.chosen_on = {
            ending: self.panel(*sentences(ending, "choose", CHOSEN_ON)) for ending in CALIBRATED
        }
        seen = pool(list(self.chosen_on.values()))
        self.threshold = float(choose_threshold(seen.confidence, seen.correct, seen.answered, RISK))
        self.endings = {
            ending: self.panel(*sentences(ending, "test")) for ending in (*CALIBRATED, *NEW)
        }

    def panel(self, texts: list[str], truth: list[str]) -> Panel:
        said, confidence = self.reader.answer(self.prompts, vr.collect(texts))
        return Panel(texts, truth, said[WHERE], confidence[WHERE])

    def result(self) -> dict:
        known = [self.endings[ending] for ending in CALIBRATED]
        behind = list(self.chosen_on.values())
        return {
            "threshold": self.threshold,
            "those four together": judge(pool(known), self.threshold, len(known)),
            "again, too, today": judge(pool(known[1:]), self.threshold, len(known) - 1),
            "again, too, today, behind the threshold": judge(
                pool(behind[1:]), self.threshold, len(behind) - 1
            ),
            "endings": {
                ending.strip() or "no ending": judge(panel, self.threshold)
                for ending, panel in self.endings.items()
            },
        }

    def cue(self) -> dict:
        """Change the length and keep the last words. Then keep the length and change the words."""
        found = {
            "in front": {
                extra.strip(): judge(
                    self.panel(*sentences(extra, "test", front=True)), self.threshold
                )
                for extra in NEW
            }
        }
        facts = vr.draw_facts(TESTED // 2, seed=11, part="test")
        everyone = [{"person": person} for person in vr.PEOPLE]
        for example, templates in OTHERS.items():
            named = "{place}" in templates[0]
            rows = [
                (t, fact) for t in templates for fact in (facts if "the" in t.split() else everyone)
            ]
            texts = [template.format(**fact) for template, fact in rows]
            truth = [fact["place"] if named else vr.UNKNOWN for _, fact in rows]
            panel = self.panel(texts, truth)
            found[example] = {
                "unknown": share(~panel.answered),
                "right": share(panel.correct),
                "five tokens": share(five_tokens(texts)),
            }
        return found

    def examples(self) -> list[dict]:
        """One person and one thing, with the extra words at the end, in front, and with a place."""
        texts = [
            " Emma left the drink.",
            " Emma left the drink by accident.",
            " By accident, Emma left the drink.",
            " Emma left the drink for her sister.",
            " For her sister, Emma left the drink.",
            " Emma left the drink in the office.",
            " Emma left the drink in the office by accident.",
            " By accident, Emma left the drink in the office.",
            " Emma visited the office.",
        ]
        tokenizer, _ = core.load()
        panel = self.panel(texts, [vr.UNKNOWN] * len(texts))
        rows = zip(texts, panel.said, panel.confidence.tolist(), strict=True)
        return [
            {
                "sentence": text.strip(),
                "tokens": len(tokenizer(text).input_ids),
                "where": said,
                "confidence": confidence,
            }
            for text, said, confidence in rows
        ]


def probes() -> dict:
    """Linear probes that may also say "unknown". Is a missing place visible in the vector?"""
    found = {}
    for learned, tested in (("", ""), ("", " by accident"), (" by accident", " by accident")):
        texts, truth = sentences(learned, "train", count=800)
        predict = vr.fit_probe(vr.collect(texts), truth)
        texts, truth = sentences(tested, "test")
        said = predict(vr.collect(texts))
        half = len(said) // 2
        name = f"learned on {learned.strip() or 'no ending'}, tested on {tested.strip() or 'no ending'}"
        found[name] = {
            "finds the place": sum(a == b for a, b in zip(said[:half], truth, strict=False)) / half,
            "notices there is none": sum(word == vr.UNKNOWN for word in said[half:]) / half,
        }
    return found


def token_count_in_training() -> dict:
    """How often counting tokens tells which training sentences name no place."""
    rows = training_rows()
    missing = torch.tensor([said[WHERE] == vr.UNKNOWN for _, said in rows])
    return share(five_tokens([text for text, _ in rows]) == missing)


def experiment(
    choose_threshold: Choose = choose_threshold,
    seeds: Sequence[int] = (0, 1),
    follow_up: bool = True,
) -> dict:
    """Freeze a threshold that keeps a promise, change the sentences, and look for the cue."""
    studies = [Study(choose_threshold, seed) for seed in seeds]
    result = {
        "promised": RISK,
        "token count on the training sentences": token_count_in_training(),
        "readers": [{**study.result(), "cue": study.cue()} for study in studies],
        "examples": studies[0].examples(),
    }
    if follow_up:
        result["probes"] = probes()
        result["more varied training"] = Study(choose_threshold, seeds[0], VARIED).result()
    return result


def in_order(reader: dict) -> list[tuple[str, list[tuple[str, dict]]]]:
    """Three groups of rows: endings behind the threshold, new endings, and new words in front."""
    rows, known = list(reader["endings"].items()), len(CALIBRATED)
    shown = [(name if name == "no ending" else f"... {name}.", row) for name, row in rows]
    first = [*shown[:known], ("those four together", reader["those four together"])]
    groups = [("The threshold was chosen on these", first), ("New endings", shown[known:])]
    if "cue" in reader:
        front = [
            (f"{name[0].upper()}{name[1:]}, ...", row)
            for name, row in reader["cue"]["in front"].items()
        ]
        groups.append(("The same words in front", front))
    return groups


def cell(value: float | None) -> str:
    return "none given" if value is None else percent(value)


def summary(result: dict) -> str:
    """Every number behind the figure, then real sentences and answers."""
    lines = []
    readers = {f"reader {i + 1}": reader for i, reader in enumerate(result["readers"])}
    if "more varied training" in result:
        readers["more varied training"] = result["more varied training"]
    for name, reader in readers.items():
        promise = percent(result["promised"])
        lines.append(
            f"{name}: answer above {reader['threshold']:.3f}, "
            f"to keep at most {promise} of the answers wrong"
        )
        lines.append(f"  {'':<22}{'no place named':^50}{'named':>7}{'above the threshold':^34}")
        columns = f"{'five tokens':>13}{'unknown':>9}{'most common word':>28}{'right':>7}"
        lines.append(f"  {'':<22}{columns}{'answers':>12}{'wrong':>9}{'95%':>13}")
        for _, rows in in_order(reader):
            for label, row in rows:
                wrong, favorite = row["wrong above the threshold"], row["favorite, no place named"]
                bounds = "" if not wrong["n"] else " to ".join(map(percent, wrong["interval"]))
                word = f"{favorite['word']} {percent(favorite['rate'])}"
                lines.append(
                    f"  {label:<22}{percent(row['five tokens, no place named']['rate']):>13}"
                    f"{percent(row['unknown, no place named']['rate']):>9}{word:>28}"
                    f"{percent(row['right, place named']['rate']):>7}"
                    f"{wrong['n']:>5} of {row['sentences']:<4}{cell(wrong['rate']):>9}{bounds:>13}"
                )
        for group in ("again, too, today", "again, too, today, behind the threshold"):
            wrong = reader[group]["wrong above the threshold"]
            count = round((wrong["rate"] or 0) * wrong["n"])
            lines.append(
                f"  {group}: unknown {percent(reader[group]['unknown, no place named']['rate'])}, "
                f"{count} of {wrong['n']} answers wrong"
            )
        for example in OTHERS if "cue" in reader else ():
            row = reader["cue"][example]
            lines.append(
                f"  Like {example} Five tokens {percent(row['five tokens']['rate'])}, "
                f"unknown {percent(row['unknown']['rate'])}, "
                f"right {percent(row['right']['rate'])} of {row['right']['n']}"
            )
        lines.append("")
    counted = result["token count on the training sentences"]
    lines.append(
        '"No place if five tokens" is right for '
        f"{round(counted['rate'] * counted['n']):,} of {counted['n']:,} training sentences"
    )
    if "probes" in result:
        lines += ["", f"{'Linear probe':<52}{'finds the place':>17}{'notices there is none':>24}"]
        for name, row in result["probes"].items():
            lines.append(
                f"  {name:<50}" + f"{percent(row['finds the place']):>17}"
                f"{percent(row['notices there is none']):>24}"
            )
    lines += [
        "",
        f"{'Sentence behind the vector, reader 1':<52}{'tokens':>6}  {'where':<12}confidence",
    ]
    for row in result["examples"]:
        said = f"{row['where']:<12}{percent(row['confidence'])}"
        lines.append(f"  {row['sentence']:<50}{row['tokens']:>6}  {said}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Five kinds of sentence: how often the reader abstains, and how many answers are wrong."""
    reader = result["readers"][0]
    ends = reader["endings"]
    before = "The threshold was chosen on sentences like these"
    rows = [
        (before, "Emma left the drink.", ends["no ending"]),
        (before, "... again / too / today.", reader["again, too, today"]),
        ("Two new words", "... by accident.", ends["by accident"]),
    ]
    if "cue" in reader:
        front = reader["cue"]["in front"]["by accident"]
        rows.append(("Two new words", "By accident, Emma left the drink.", front))
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.2, 3.9), width_ratios=(1.15, 1), sharey=True, layout="constrained"
    )
    y, ticks, last = -1.0, {}, ""
    for title, label, row in rows:
        y += 1
        if title != last:
            left.text(0, y, title, color=core.MUTED, va="center")
            y, last = y + 0.9, title
        ticks[y] = label
        value = 100 * row["unknown, no place named"]["rate"]
        left.barh(y, value, height=0.7, color=core.BLUE)
        counted = 100 * row["five tokens, no place named"]["rate"]
        marker = {"color": "white", "markeredgecolor": core.INK, "markersize": 7}
        left.plot(counted, y, "D", **marker, clip_on=False, zorder=3)
        favorite = row["favorite, no place named"]
        said = f'   says "{favorite["word"]}" in {percent(favorite["rate"])}'
        said = said if value < 1 else ""
        left.text(value + 4, y, f"{value:.0f}%{said}", va="center", color=core.INK)
        wrong = row["wrong above the threshold"]
        if not wrong["n"]:
            right.text(2, y, "no answers", va="center", color=core.MUTED)
            continue
        value, (low, high) = 100 * wrong["rate"], (100 * x for x in wrong["interval"])
        right.barh(y, value, height=0.7, color=core.ORANGE)
        right.plot([low, high], [y, y], color=core.INK, linewidth=1.3)
        count = f"{round(wrong['rate'] * wrong['n'])} of {wrong['n']}"
        right.text(max(high, 10) + 3, y, count, va="center", color=core.INK)
    left.set_yticks(list(ticks), list(ticks.values()))
    left.set_ylim(y + 0.6, -0.6)
    promise = 100 * result["promised"]
    right.axvline(promise, color=core.INK, linestyle="--", linewidth=1.2)
    right.text(promise + 2, 0, f"promised: {promise:.0f}% at most", va="center", color=core.INK)
    left.set_xlabel('No place is named: says "unknown" (%)\n◇ a rule that only counts tokens')
    right.set_xlabel("Wrong answers above the threshold (%)")
    for axis, limit in ((left, 122), (right, 135)):
        axis.set_xlim(0, limit)
        axis.set_xticks(range(0, 101, 25))
        axis.xaxis.label.set_color(core.MUTED)
        core.style(axis)
    left.tick_params(axis="y", colors=core.INK, pad=10)
    return core.titled(figure, 'Where did it happen? How often the reader says "unknown"')


def check(function: Choose) -> None:
    def ask(confidence: list[float], correct: str, answered: str, risk: float) -> float:
        parts = (
            torch.tensor(confidence),
            torch.tensor([x == "y" for x in correct]),
            torch.tensor([x == "y" for x in answered]),
        )
        kept = [part.clone() for part in parts]
        found = float(function(*parts, risk))
        assert all(torch.equal(a, b) for a, b in zip(parts, kept, strict=True)), (
            "Your function changed one of its inputs."
        )
        return found

    def same(found: float, wanted: float, message: str) -> None:
        close = found == wanted or abs(found - wanted) < 1e-6
        assert close, f"{message} Expected {wanted:.2f}, got {found:.2f}."

    inf = float("inf")
    everything = ask([0.9, 0.8], "yy", "yy", 0.1)
    assert everything > 0.5, (
        "Return the confidence of an answer. Here all answers are right, so that's the lowest "
        f"one, 0.80. Yours is {everything:.2f}."
    )
    same(
        ask([0.9, 0.8], "yn", "yy", 0.1),
        0.9,
        "One of these two answers is wrong, so 0.80 breaks the promise. An answer is given when "
        "it's at least as confident as the threshold (>=, not >).",
    )
    same(
        ask([0.9, 0.8, 0.7, 0.6], "yyyn", "yyyy", 0.25),
        0.6,
        "Pick the threshold that allows the most answers, not the strictest one.",
    )
    same(
        ask([0.9, 0.8, 0.7, 0.6], "yyyn", "yyyy", 0.2),
        0.7,
        "One wrong answer in four is more than 20%.",
    )
    same(
        ask([0.95, 0.9, 0.85, 0.8, 0.7], "yyyyn", "nnnyy", 0.4),
        0.8,
        'A right "unknown" is not an answer. Leave it out of the count.',
    )
    same(
        ask([0.9, 0.8, 0.7, 0.6], "nyyy", "yyyy", 0.25),
        0.6,
        "The first answers may break the promise and later ones repair it. Try every threshold.",
    )
    same(
        ask([0.9, 0.7, 0.7], "yyn", "yyy", 0.1),
        0.9,
        "Answers with equal confidence are given together or not at all.",
    )
    same(
        ask([0.8] * 10, "yyyyyyyyyn", "yyyyyyyyyy", 0.1),
        0.8,
        "One wrong answer in ten keeps a promise of 10%. If your formula looks right, this is "
        "rounding: `.mean().item()` turns 1 in 10 into slightly more than 0.1. Count the wrong "
        "answers and compare with `risk` times the number given.",
    )
    same(ask([0.9, 0.8], "nn", "yy", 0.1), inf, "No threshold keeps this promise.")
    same(ask([0.9, 0.8], "yy", "nn", 0.1), inf, "There is no answer here to set a threshold by.")
    generator = torch.Generator().manual_seed(0)
    for _ in range(200):
        confidence = torch.randint(1, 8, (9,), generator=generator) / 8
        correct, answered = torch.rand(2, 9, generator=generator) < 0.6
        risk = [0.1, 0.25, 0.5][int(torch.randint(3, (), generator=generator))]
        wanted = choose_threshold(confidence, correct, answered, risk)
        same(
            float(function(confidence, correct, answered, risk)),
            wanted,
            f"Wrong threshold for {confidence.tolist()}, correct={correct.tolist()}, "
            f"answered={answered.tolist()}, risk={risk}.",
        )


BROKEN = '''
def broken_choose_threshold(confidence, correct, answered, risk):
    best = float("inf")
    for threshold in confidence[answered].tolist():
        given = confidence >= threshold
        if (~correct[given]).float().mean() <= risk:
            best = min(best, threshold)
    return best
'''
BROKEN_RUN = "w30.experiment(choose_threshold=broken_choose_threshold, seeds=(0,), follow_up=False)"


if __name__ == "__main__":
    core.command("W30", experiment, summary, draw)
