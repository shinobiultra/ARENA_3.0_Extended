"""W30: can a reader that may say "unknown" be trusted when it does answer?

The reader now trains on sentences that leave something out. We choose a confidence threshold on
one set of sentences, freeze it, and count wrong answers on sentences with other endings. Then we
ask which cue the reader used, and whether the state holds a better one.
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
# The first two groups here have five tokens too. The others end with a thing but are longer.
OTHERS = {
    "Emma visited the office.": (" {person} visited the {place}.",),
    "Emma fell by accident.": (" {person} fell by accident.", " {person} won by accident."),
    "Emma never really left the drink.": (" {person} never really {verb} the {thing}.",),
    "Emma left the drink with the lamp.": (" {person} {verb} the {thing} with the {second}.",),
    "Emma left the drink and the lamp.": (" {person} {verb} the {thing} and the {second}.",),
}
# Does the state show that no place is named? The first two are the sentences the reader knows: the
# one with a place is always three tokens longer. The other two turn that around. The second probe
# learns from all four. No probe learns from the last kind of sentence, which is as long as FULL.
SHORT_WITHOUT, LONG_WITH = vr.NO_PLACE, vr.FULL
LONG_WITHOUT, SHORT_WITH = (
    OTHERS["Emma left the drink with the lamp."][0],
    OTHERS["Emma visited the office."][0],
)
SHORTER, EQUAL = "three tokens shorter", "equally long and new to every probe"
EQUAL_WITH = "equally long"
OPPONENTS = {
    SHORTER: SHORT_WITHOUT,
    EQUAL_WITH: LONG_WITHOUT,
    EQUAL: OTHERS["Emma left the drink and the lamp."][0],
}
PLAIN_PROBE, FAIR_PROBE = "probe, the reader's kinds of sentence", "probe, both lengths of each"
READER = "the reader's own unknown"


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
    """A reader that may say "unknown"."""
    name = "W30-varied-endings" if endings else "W30-plain"
    return vr.ready(name, training_rows(endings), STEPS, seed)


class Study:
    """One trained reader, with a threshold chosen once."""

    def __init__(self, choose_threshold: Choose, seed: int, endings: tuple[str, ...] = ()) -> None:
        self.reader = trained(seed, endings)
        self.prompts = vr.Prompts([vr.QUESTIONS["place"]])
        self.chosen_on = {
            ending: self.panel(*sentences(ending, "choose", CHOSEN_ON)) for ending in CALIBRATED
        }
        seen = pool(list(self.chosen_on.values()))
        self.threshold, self.stricter = (
            float(choose_threshold(seen.confidence, seen.correct, seen.answered, risk))
            for risk in (RISK, RISK / 2)
        )
        self.endings = {
            ending: self.panel(*sentences(ending, "test")) for ending in (*CALIBRATED, *NEW)
        }

    def panel(self, texts: list[str], truth: list[str]) -> Panel:
        said, confidence = self.reader.answer(self.prompts, vr.collect(texts))
        return Panel(texts, truth, said[0], confidence[0])

    def result(self) -> dict:
        known = [self.endings[ending] for ending in CALIBRATED]
        behind = list(self.chosen_on.values())
        return {
            "threshold": self.threshold,
            "those four together": judge(pool(known), self.threshold, len(known)),
            "those four together, behind the threshold": judge(
                pool(behind), self.threshold, len(behind)
            ),
            "chosen for half the risk": {
                "threshold": self.stricter,
                "those four together": judge(pool(known), self.stricter, len(known)),
            },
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
        facts = with_second_thing(vr.draw_facts(TESTED // 2, seed=11, part="test"), seed=12)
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
            " Emma left the drink with the lamp.",
            " Emma left the drink and the lamp.",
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


def with_second_thing(facts: list[vr.Facts], seed: int) -> list[vr.Facts]:
    rng = random.Random(seed)
    return [
        {**fact, "second": rng.choice([word for word in vr.THINGS if word != fact["thing"]])}
        for fact in facts
    ]


def score_by_probe(without: Tensor, named: Tensor) -> Callable[[Tensor], Tensor]:
    """Ridge regression to 1 for the states without a place and 0 for those with one."""
    states = torch.cat([without, named])
    target = torch.cat([torch.ones(len(without)), torch.zeros(len(named))])
    mean, middle = states.mean(0), target.mean()
    centered = states - mean
    gram = centered @ centered.T
    ridge = 0.3 * gram.diagonal().mean() * torch.eye(len(gram))
    weights = centered.T @ torch.linalg.solve(gram + ridge, target - middle)
    return lambda donors: (donors - mean) @ weights + middle


def ranked_right(without: Tensor, named: Tensor) -> Tensor:
    """Pair every sentence without a place with every sentence that has one: `[without, named]`.

    1 where the one without gets the higher score, and 0.5 for a tie. The average is the share of
    pairs in the right order. A coin flip gets 50%.
    """
    return (without[:, None] > named).float() + 0.5 * (without[:, None] == named).float()


def place_in_state(
    reader: vr.Reader,
    endings: Sequence[str] = (*CALIBRATED, *NEW),
    learned: int = 150,
    tested: int = 120,
) -> dict:
    """Is the missing place visible in the state, or only the length of the sentence?

    Three scores for "no place is named": two linear probes and the reader's own probability of
    *unknown*. For each ending, we compare sentences with a place to three kinds without one.
    """
    known = with_second_thing(vr.draw_facts(learned, seed=21), seed=21)
    asked = with_second_thing(vr.draw_facts(tested, seed=22, part="test"), seed=22)
    half = learned // 2

    def states(template: str, facts: list[vr.Facts], ending: str = "") -> Tensor:
        return vr.collect(vr.write(template, facts, ending))

    both = [
        torch.cat([states(short, known[:half]), states(long, known[half:])])
        for short, long in ((SHORT_WITHOUT, LONG_WITHOUT), (SHORT_WITH, LONG_WITH))
    ]
    prompts = vr.Prompts([vr.QUESTIONS["place"]])
    unknown = vr.core.token(f" {vr.UNKNOWN}")

    @torch.no_grad()
    def own(donors: Tensor) -> tuple[Tensor, Tensor]:
        chances = reader.scores(prompts, donors)[0].softmax(-1)
        return chances[:, unknown], chances.argmax(-1) == unknown

    def at_half(score: Callable[[Tensor], Tensor]) -> Callable[[Tensor], tuple[Tensor, Tensor]]:
        return lambda donors: (score(donors), score(donors) > 0.5)

    plain = score_by_probe(states(SHORT_WITHOUT, known), states(LONG_WITH, known))
    scorers = {PLAIN_PROBE: at_half(plain), FAIR_PROBE: at_half(score_by_probe(*both)), READER: own}
    found: dict = {"sentences of each kind": tested, "endings": {}}
    for ending in endings:
        row = found["endings"][ending.strip() or "no ending"] = {}
        for opponent, template in OPPONENTS.items():
            row[opponent] = {}
            for name, score in scorers.items():
                (without, noticed), (named, false_alarm) = (
                    score(states(one, asked, ending)) for one in (template, LONG_WITH)
                )
                right = ranked_right(without, named).cpu()
                row[opponent][name] = {
                    "notices": noticed.float().mean().item(),
                    "false alarms": false_alarm.float().mean().item(),
                    "right order": right.mean().item(),
                    "interval": pairs_interval(right),
                }
    return found


def pairs_interval(right: Tensor, draws: int = 1000) -> list[float]:
    """Resample the facts behind the sentences. Row i and column i share theirs."""
    with torch.device("cpu"):
        generator = torch.Generator().manual_seed(0)
        picks = torch.randint(len(right), (draws, len(right)), generator=generator)
        rates = torch.stack([right[pick][:, pick].mean() for pick in picks])
        return rates.quantile(torch.tensor([0.025, 0.975])).tolist()


# Is the warning about the place, or about the length? The first two are as long as a sentence with
# a place, but name none. The last one is as short as a sentence without one.
WARNED = {
    "Late last night Emma left the drink by accident.": (
        " Late last night {person} {verb} the {thing}."
    ),
    "Emma left the drink and the lamp by accident.": OPPONENTS[EQUAL],
    "Emma visited the office by accident.": SHORT_WITH,
}


def quiet_unknown(reader: vr.Reader, choose_threshold: Choose) -> dict:
    """Use the reader's probability of *unknown* as a warning that no place is named.

    The cut-off comes from the exercise's function and the same endings: at most 10% of these
    warnings are about a sentence that does name a place.
    """
    prompts, unknown = vr.Prompts([vr.QUESTIONS["place"]]), vr.core.token(f" {vr.UNKNOWN}")

    @torch.no_grad()
    def ask(texts: list[str]) -> tuple[Tensor, Tensor]:
        """The probability of *unknown*, and whether the reader says it."""
        chances = reader.scores(prompts, vr.collect(texts))[0].softmax(-1)
        return chances[:, unknown], chances.argmax(-1) == unknown

    chosen_on = [sentences(ending, "choose", CHOSEN_ON) for ending in CALIBRATED]
    quiet = torch.cat([ask(texts)[0] for texts, _ in chosen_on])
    missing = torch.tensor([word == vr.UNKNOWN for _, truth in chosen_on for word in truth])
    cut = float(choose_threshold(quiet, missing, torch.ones_like(missing), RISK))
    found: dict = {"cut-off": f"{cut:.3g}", "endings": {}, "other sentences": {}}
    for ending in (*CALIBRATED, *NEW):
        texts, truth = sentences(ending, "test")
        (chance, says), none = ask(texts), torch.tensor([word == vr.UNKNOWN for word in truth])
        found["endings"][ending.strip() or "no ending"] = {
            "says unknown, no place named": share(says[none]),
            "warned, no place named": share(chance[none] >= cut),
            "warned, place named": share(chance[~none] >= cut),
        }
    facts = with_second_thing(vr.draw_facts(TESTED // 2, seed=22, part="test"), seed=22)
    for example, template in WARNED.items():
        texts = vr.write(template, facts, " by accident")
        (tokens,) = {len(core.load()[0](text).input_ids) for text in texts}
        found["other sentences"][example] = {
            "tokens": tokens,
            "warned": share(ask(texts)[0] >= cut),
        }
    return found


def token_count_in_training() -> dict:
    """How often counting tokens tells which training sentences name no place."""
    rows = training_rows()
    missing = torch.tensor([said[WHERE] == vr.UNKNOWN for _, said in rows])
    return share(five_tokens([text for text, _ in rows]) == missing)


def experiment(
    choose_threshold: Choose = choose_threshold,
    seeds: Sequence[int] = (0,),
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
        result["unknown as a warning"] = quiet_unknown(studies[0].reader, choose_threshold)
    return result


def with_the_varied_reader() -> dict:
    """The experiment, plus the second exercise's new reader. Its introduction quotes these."""
    return experiment() | {"more varied training": Study(choose_threshold, 0, VARIED).result()}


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
        for group in (
            "those four together, behind the threshold",
            "again, too, today",
            "again, too, today, behind the threshold",
        ):
            wrong = reader[group]["wrong above the threshold"]
            count = round((wrong["rate"] or 0) * wrong["n"])
            lines.append(
                f"  {group}: unknown {percent(reader[group]['unknown, no place named']['rate'])}, "
                f"{count} of {wrong['n']} answers wrong"
            )
        half = reader["chosen for half the risk"]
        wrong = half["those four together"]["wrong above the threshold"]
        lines.append(
            f"  chosen for {percent(result['promised'] / 2)} instead, threshold "
            f"{half['threshold']:.3f}: those four together, "
            f"{round((wrong['rate'] or 0) * wrong['n'])} of {wrong['n']} answers wrong"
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
    lines += [
        "",
        f"{'Sentence behind the vector, reader 1':<52}{'tokens':>6}  {'where':<12}confidence",
    ]
    for row in result["examples"]:
        said = f"{row['where']:<12}{percent(row['confidence'])}"
        lines.append(f"  {row['sentence']:<50}{row['tokens']:>6}  {said}")
    return "\n".join(lines)


def more(result: dict) -> str:
    """What the guide asks about later: the reader's own probability of *unknown* as a warning."""
    found = result["unknown as a warning"]
    lines = [
        f"Warn when the probability of *unknown* reaches the cut-off (about {float(found['cut-off']):.3g}).",
        "We chose it on the same sentences as the answer threshold.",
        f"  {'':<22}{'no place named: says unknown':>30}{'gets a warning':>24}{'place named: warning':>30}",
    ]

    def cell(row: dict) -> str:
        low, high = map(percent, row["interval"])
        return f"{percent(row['rate'])} [{low}, {high}]"

    for name, row in found["endings"].items():
        label = name if name == "no ending" else f"... {name}."
        says, right, false = map(cell, row.values())
        lines.append(f"  {label:<22}{says:>30}{right:>24}{false:>30}")
    lines += ["", f"{'Other sentences':<56}{'tokens':>6}{'gets a warning':>24}"]
    for text, row in found["other sentences"].items():
        lines.append(f"  {text:<54}{row['tokens']:>6}{cell(row['warned']):>24}")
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


def try_calibration(
    chosen_on: Sequence[str], tested_on: str = " by accident", seed: int = 0
) -> None:
    """Choose the threshold on endings of your own, then see what it does and what it costs."""
    reader = trained(seed, ())
    prompts = vr.Prompts([vr.QUESTIONS["place"]])

    def ask(ending: str, part: str, count: int) -> Panel:
        texts, truth = sentences(ending, part, count)
        said, confidence = reader.answer(prompts, vr.collect(texts))
        return Panel(texts, truth, said[0], confidence[0])

    seen = pool([ask(ending, "choose", CHOSEN_ON) for ending in chosen_on])
    threshold = choose_threshold(seen.confidence, seen.correct, seen.answered, RISK)
    names = ", ".join(repr(ending.strip()) if ending else "nothing extra" for ending in chosen_on)
    print(f"Chosen on sentences that end in {names}: ", end="")
    if threshold == float("inf"):
        print("no threshold keeps the promise, so the reader never answers")
    else:
        print(f"threshold {threshold:.3f}")
    for ending in dict.fromkeys(("", tested_on)):
        tested = ask(ending, "test", TESTED)
        given = tested.answered & (tested.confidence >= threshold)
        wrong, right = (int((given & hits).sum()) for hits in (~tested.correct, tested.correct))
        possible = int((tested.answered & tested.correct).sum())
        print(
            f"  {repr(ending.strip()) if ending else 'nothing extra'}: {right + wrong} answers, "
            f"{wrong} wrong. It gives {right} of its {possible} right answers"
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
    close = ask([0.8101, 0.8102], "ny", "yy", 0.1)
    assert abs(close - 0.8102) < 5e-5, (
        "Use each confidence as it is, without rounding. Here 0.8102 is right and 0.8101 is wrong, "
        f"so the threshold is 0.8102. Yours is {close:.4f}."
    )
    tiny = ask([3.17e-9, 1.61e-9], "yn", "yy", 0.1)
    assert torch.tensor(tiny) == torch.tensor(3.17e-9), (
        "Keep tiny probabilities at their original precision. Here only the first answer is "
        f"right. Its confidence is 3.17e-9, but your threshold was {tiny:.6g}."
    )
    same(
        ask([0.99 - 0.01 * i for i in range(11)], "y" * 11, "y" * 11, 0.1),
        0.89,
        "Eleven right answers, so the threshold is the confidence of the eleventh.",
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
    vr.command("W30", with_the_varied_reader, summary, draw, more)
