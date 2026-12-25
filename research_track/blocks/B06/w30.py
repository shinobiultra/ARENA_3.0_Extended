"""W30: can a reader that may say "unknown" be trusted when it does answer?

The reader now trains on sentences that leave something out. We choose a confidence threshold on
one set of sentences, freeze it, and count wrong answers on sentences with other endings.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import vector_reader as vr
from .w29 import WHERE, cross, percent

RISK = 0.10
STEPS, SENTENCES, TESTED = 250, 2000, 240
CHOSEN_ON = 480  # sentences per ending. With half as many, the promise often breaks by luck.
# The words between the last noun and the full stop. All chosen before the final runs.
CALIBRATED = ("", " again", " too", " today")
NEW = (" on Monday", " in the morning", " in the rain", " for her sister", " by accident")
VARIED = (" again", " on Monday", " last week", " for a friend")
COVERAGE = (0.1, 0.2, 0.4)


def choose_threshold(confidence: Tensor, correct: Tensor, answered: Tensor, risk: float) -> float:
    """Return the lowest confidence at which at most `risk` of the given answers are wrong.

    An answer is given when `answered` is true and its confidence is at least the threshold.
    "unknown" is not an answer. If no threshold keeps the promise, return infinity.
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


def sentences(ending: str, part: str, count: int = TESTED) -> tuple[list[str], list[str]]:
    """Sentences with one ending and the place each names. Half of them name none."""
    facts = vr.draw_facts(count, seed=11, part=part)
    named, unnamed = facts[: count // 2], facts[count // 2 :]
    texts = vr.write(vr.FULL, named, ending) + vr.write(vr.NO_PLACE, unnamed, ending)
    return texts, [fact["place"] for fact in named] + [vr.UNKNOWN] * len(unnamed)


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


def judge(panel: Panel, threshold: float) -> dict:
    given = panel.answered & (panel.confidence >= threshold)
    unnamed = [
        (word, value)
        for word, value, named in zip(
            panel.said, panel.confidence.tolist(), panel.named.tolist(), strict=True
        )
        if not named
    ]
    favorite, times = Counter(word for word, _ in unnamed).most_common(1)[0]
    return {
        "unknown, no place named": share(~panel.answered[~panel.named]),
        "right, place named": share(panel.correct[panel.named]),
        "wrong above the threshold": share(~panel.correct[given]),
        "sentences": len(panel.said),
        "favorite, no place named": {
            "word": favorite,
            "rate": times / len(unnamed),
            "confidence": sum(value for word, value in unnamed if word == favorite) / times,
        },
    }


class Study:
    """One trained reader, with a threshold chosen once."""

    def __init__(self, choose_threshold: Choose, seed: int, endings: Sequence[str] = ()) -> None:
        self.reader = vr.train(cross, training_rows(endings), STEPS, seed)
        self.prompts = vr.Prompts(list(vr.QUESTIONS.values()))
        seen = pool([self.panel(ending, "choose", CHOSEN_ON) for ending in CALIBRATED])
        self.threshold = float(choose_threshold(seen.confidence, seen.correct, seen.answered, RISK))
        self.panels = {ending: self.panel(ending, "test") for ending in (*CALIBRATED, *NEW)}

    def panel(self, ending: str, part: str, count: int = TESTED) -> Panel:
        texts, truth = sentences(ending, part, count)
        said, confidence = self.reader.answer(self.prompts, vr.collect(texts))
        return Panel(texts, truth, said[WHERE], confidence[WHERE])

    def result(self) -> dict:
        fresh = pool([self.panels[ending] for ending in CALIBRATED])
        return {
            "threshold": self.threshold,
            "those four together": judge(fresh, self.threshold),
            "endings": {
                ending.strip() or "no ending": judge(panel, self.threshold)
                for ending, panel in self.panels.items()
            },
        }

    def examples(self) -> list[dict]:
        """One person and one thing, with and without a place, under four endings."""
        fact = {"person": "Emma", "verb": "left", "thing": "drink", "place": "office"}
        rows = []
        for template in (vr.NO_PLACE, vr.FULL):
            for ending in ("", " in the rain", " for her sister", " by accident"):
                text = vr.write(template, [fact], ending)
                said, confidence = self.reader.answer(self.prompts, vr.collect(text))
                row = {"sentence": text[0].strip(), "where": said[WHERE][0]}
                rows.append({**row, "confidence": confidence[WHERE, 0].item()})
        return rows


@torch.no_grad()
def guess(panel: Panel) -> Panel:
    """GPT-2 finishes "Emma left the drink in the" with the best of our 38 places.

    It never sees the vector, so this is what the rest of the sentence gives away.
    """
    starts = [" ".join(text.rstrip(".").split()[:4]) for text in panel.texts]
    resid = core.embed(core.encode([f" {start} in the" for start in starts]))
    for index in range(core.LAYERS):
        resid, _ = core.run_block(index, resid)
    choices = torch.tensor([core.token(f" {place}") for place in vr.PLACES])
    confidence, best = core.lens(resid[:, -1]).softmax(-1)[:, choices].max(-1)
    return Panel(panel.texts, panel.truth, [vr.PLACES[i] for i in best.tolist()], confidence)


def wrong_at_coverage(panel: Panel) -> dict:
    """Give the most confident answers first, until a fixed share of sentences has one."""
    ranked = torch.where(panel.answered, panel.confidence, -1.0).argsort(descending=True)
    found = {}
    for coverage in COVERAGE:
        first = ranked[: round(coverage * len(ranked))]
        enough = bool(panel.answered[first].all())
        found[percent(coverage)] = (~panel.correct[first]).float().mean().item() if enough else None
    return found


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


def experiment(
    choose_threshold: Choose = choose_threshold,
    seeds: Sequence[int] = (0, 1),
    follow_up: bool = True,
) -> dict:
    """Freeze a threshold that keeps a promise, then change the end of the sentences."""
    studies = [Study(choose_threshold, seed) for seed in seeds]
    first = studies[0]
    result = {
        "promised": RISK,
        "readers": [study.result() for study in studies],
        "examples": first.examples(),
    }
    if follow_up:
        plain, accident = first.panels[""], first.panels[" by accident"]
        result["wrong at coverage"] = {
            "reader, no ending": wrong_at_coverage(plain),
            "guess without the vector": wrong_at_coverage(guess(plain)),
            "reader, by accident": wrong_at_coverage(accident),
        }
        result["probes"] = probes()
        result["more varied training"] = Study(choose_threshold, seeds[0], VARIED).result()
    return result


def in_order(reader: dict) -> list[tuple[str, dict]]:
    """The endings behind the threshold, those four together, then the new endings."""
    rows, known = list(reader["endings"].items()), len(CALIBRATED)
    return [*rows[:known], ("those four together", reader["those four together"]), *rows[known:]]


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
        groups = f"{'no place named':^36}{'place named':^14}{'above the threshold':^36}"
        lines.append(f"  {'':<24}{groups}")
        columns = f"{'unknown':>9}{'most common word':>27}{'right':>14}{'answers':>12}"
        lines.append(f"  {'sentence ends with':<24}{columns}{'wrong':>10}{'95%':>14}")
        for ending, row in in_order(reader):
            wrong, favorite = row["wrong above the threshold"], row["favorite, no place named"]
            bounds = "" if wrong["n"] == 0 else " to ".join(percent(x) for x in wrong["interval"])
            word = f"{favorite['word']} {percent(favorite['rate'])}"
            lines.append(
                f"  {ending:<24}{percent(row['unknown, no place named']['rate']):>9}{word:>27}"
                f"{percent(row['right, place named']['rate']):>14}"
                f"{wrong['n']:>5} of {row['sentences']:<4}{cell(wrong['rate']):>11}{bounds:>14}"
            )
        lines.append("")
    if "wrong at coverage" in result:
        table = result["wrong at coverage"]
        heads = "".join(f"{f'{share} answered':>16}" for share in next(iter(table.values())))
        lines.append(f"{'Wrong, most confident answers first':<40}{heads}")
        for name, row in table.items():
            lines.append(f"  {name:<38}" + "".join(f"{cell(x):>16}" for x in row.values()))
        lines += ["", f"{'Linear probe':<52}{'finds the place':>17}{'notices there is none':>24}"]
        for name, row in result["probes"].items():
            lines.append(
                f"  {name:<50}" + f"{percent(row['finds the place']):>17}"
                f"{percent(row['notices there is none']):>24}"
            )
        lines.append("")
    lines.append(f"{'Sentence behind the vector, reader 1':<56}{'where':<12}confidence")
    for row in result["examples"]:
        lines.append(f"  {row['sentence']:<54}{row['where']:<12}{percent(row['confidence'])}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How often each ending gets "unknown", and how many answers above the threshold are wrong."""
    rows = in_order(result["readers"][0])
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(8.8, 4.9), width_ratios=(1.25, 1), sharey=True, layout="constrained"
    )
    known = len(CALIBRATED) + 1  # and the four together
    places = [y + 0.9 * (y >= known) for y in range(len(rows))]
    for y, (_, row) in zip(places, rows, strict=True):
        value = 100 * row["unknown, no place named"]["rate"]
        left.barh(y, value, height=0.7, color=core.BLUE)
        favorite = row["favorite, no place named"]
        said = f'   most often "{favorite["word"]}", {percent(favorite["rate"])}'
        said = "" if favorite["word"] == vr.UNKNOWN else said
        left.text(value + 2, y, f"{value:.0f}%{said}", va="center", color=core.INK)
        wrong = row["wrong above the threshold"]
        if wrong["n"]:
            value, (low, high) = 100 * wrong["rate"], (100 * x for x in wrong["interval"])
            right.barh(y, value, height=0.7, color=core.ORANGE)
            right.plot([low, high], [y, y], color=core.INK, linewidth=1.3)
            right.text(high + 2, y, f"{value:.0f}% of {wrong['n']}", va="center", color=core.INK)
        else:
            right.text(2, y, "no answers", va="center", color=core.MUTED)
    names = [f"... {name}." if f" {name}" in CALIBRATED + NEW else name for name, _ in rows]
    left.set_yticks(places, names)
    left.text(0, -0.85, "The threshold was chosen on these endings", color=core.MUTED, fontsize=9)
    left.text(0, places[known] - 0.6, "New endings", color=core.MUTED, fontsize=9)
    left.set_ylim(places[-1] + 0.6, -1.2)
    promise = 100 * result["promised"]
    right.axvline(promise, color=core.INK, linestyle="--", linewidth=1.2)
    right.text(promise + 1.5, -0.85, f"promised: {promise:.0f}% at most", fontsize=9)
    left.set_xlabel('Says "unknown" when no place is named (%)', color=core.MUTED)
    right.set_xlabel("Wrong answers above the threshold (%)", color=core.MUTED)
    for axis, limit in ((left, 125), (right, 135)):
        axis.set_xlim(0, limit)
        axis.set_xticks(range(0, 101, 25))
        core.style(axis)
    left.tick_params(axis="y", colors=core.INK)
    return core.titled(
        figure, "The same reader and threshold, with other words before the full stop"
    )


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
