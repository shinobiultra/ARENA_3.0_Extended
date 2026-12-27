"""W29, second exercise: with two places in one sentence, which one does the reader name?

W29's reader fails when the place comes first. It may be lost, or it may name the wrong word. Two
places in one sentence can tell. Then we train a reader on both word orders and ask again.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from . import gpt2_core as core
from . import vector_reader as vr
from . import w29

TESTED = 120  # each sentence is asked twice, with its two places exchanged
PLACE_FIRST = " In the {place}, {person} talked about the {other}."
FIRST, LAST = "place first", "place last"
KINDS = "true", "other", "neither"
ONE_ORDER, BOTH_ORDERS = "trained on one word order", "trained on both word orders"
EXAMPLE = {"person": "Emma", "verb": "left", "thing": "drink", "place": "office", "other": "garden"}

Ask = Callable[[str, list[dict]], list[str]]


def two_places(
    ask: Callable[[str, list[dict]], list[str]], sentences: list[dict], place_first: str
) -> dict[str, dict[str, float]]:
    """Which of its two places does a reader name? Every sentence has a `"place"`, where it
    happened, and an `"other"` place, which is only mentioned. `ask(template, sentences)` fills the
    template with each sentence and returns the reader's answers to "where". In the template
    `place_first` the true place comes first. Write a second one with the same words in which it
    comes last. With each template, ask about every sentence twice, the second time with its two
    places exchanged. Return `{"place first": shares, "place last": shares}`, where `shares` holds
    the parts of all answers that name the `"true"` place, the `"other"` place and `"neither"`.
    """
    place_last = " {person} talked about the {other} in the {place}."
    exchanged = [{**one, "place": one["other"], "other": one["place"]} for one in sentences]
    both = sentences + exchanged
    found = {}
    for name, template in (("place first", place_first), ("place last", place_last)):
        pairs = list(zip(ask(template, both), both, strict=True))
        true = sum(word == one["place"] for word, one in pairs) / len(pairs)
        other = sum(word == one["other"] for word, one in pairs) / len(pairs)
        found[name] = {"true": true, "other": other, "neither": 1 - true - other}
    return found


Test = Callable[[Ask, list[dict], str], dict[str, dict[str, float]]]


# Sentences and readers


def with_another_place(facts: list[vr.Facts], seed: int) -> list[vr.Facts]:
    """Give every sentence a second place, drawn at random."""
    rng = random.Random(seed)
    return [
        {**fact, "other": rng.choice([word for word in vr.PLACES if word != fact["place"]])}
        for fact in facts
    ]


def rows(both_orders: bool) -> list[tuple[str, list[str]]]:
    """W29's training sentences. With `both_orders`, every second one has its place first."""
    found = []
    for index, fact in enumerate(vr.draw_facts(w29.SENTENCES, seed=100)):
        template = vr.PLACE_FIRST if both_orders and index % 2 else vr.FULL
        found.append((vr.write(template, [fact])[0], vr.answers(template, fact)))
    return found


@cache
def trained_on_both(seed: int) -> vr.Reader:
    """The reader of W29 with as many sentences and steps, in two word orders."""
    return vr.train(rows(both_orders=True), w29.STEPS, seed)


def about_where(reader: vr.Reader) -> Ask:
    """Turn a reader into a function that writes sentences and asks "where"."""
    prompts = vr.Prompts([vr.QUESTIONS["place"]])

    def ask(template: str, facts: list[dict]) -> list[str]:
        (said,), _ = reader.answer(prompts, vr.collect(vr.write(template, facts)))
        return said

    return ask


def probe(texts: list[str], places: list[str]) -> Ask:
    """A linear probe instead of a reader. It learns to name the place from these sentences."""
    predict = vr.fit_probe(vr.collect(texts), places)
    return lambda template, facts: predict(vr.collect(vr.write(template, facts)))


def probes(two_places: Test, sentences: list[vr.Facts]) -> dict:
    """Is the true place in the vector? One probe learns from W29's sentences, one from ours."""
    learned = rows(both_orders=False)[:1000]
    known = with_another_place(vr.draw_facts(1000, seed=101), seed=6)
    orders = PLACE_FIRST, " {person} talked about the {other} in the {place}."
    texts = [vr.write(orders[index % 2], [fact])[0] for index, fact in enumerate(known)]
    found = {
        "from W29's sentences": probe([text for text, _ in learned], [a[2] for _, a in learned]),
        "from sentences with two places": probe(texts, [fact["place"] for fact in known]),
    }
    return {name: measure(two_places, ask, sentences) for name, ask in found.items()}


# The experiment


def measure(two_places: Test, ask: Ask, sentences: list[vr.Facts]) -> dict:
    """Run the test and add 95% intervals. They resample sentences, each with both its versions."""
    asked: dict[str, list[tuple[vr.Facts, str]]] = {}

    def remember(template: str, facts: list[vr.Facts]) -> list[str]:
        said = ask(template, facts)
        asked.setdefault(FIRST if template == PLACE_FIRST else LAST, []).extend(
            zip(facts, said, strict=True)
        )
        return said

    shares = two_places(remember, [dict(one) for one in sentences], PLACE_FIRST)
    found: dict = {}
    for order, pairs in asked.items():
        hits: dict[str, dict[tuple, list[bool]]] = {kind: {} for kind in KINDS}
        for one, word in pairs:
            same = (*(one[slot] for slot in ("person", "verb", "thing")),)
            same += tuple(sorted((one["place"], one["other"])))
            true, other = word == one["place"], word == one["other"]
            for kind, hit in zip(KINDS, (true, other, not true and not other), strict=True):
                hits[kind].setdefault(same, []).append(hit)
        strange = [word for one, word in pairs if word not in (one["place"], one["other"])]
        with torch.device("cpu"):  # also when the reader itself is on a GPU
            found[order] = {
                kind: {
                    "rate": float(shares[order][kind]),
                    "interval": core.interval(
                        torch.tensor([sum(row) / len(row) for row in hits[kind].values()])
                    ),
                }
                for kind in KINDS
            }
        found[order]["answers"] = len(pairs)
        if strange:
            word, times = Counter(strange).most_common(1)[0]
            found[order]["says most often instead"] = {"word": word, "times": times}
    return found


def one_place(ask: Ask) -> dict:
    """The old test: one place in the sentence, and how often the reader names it."""
    facts = vr.draw_facts(w29.TESTED, seed=9, part="test")
    return {
        name: w29.rate([a == b["place"] for a, b in zip(ask(template, facts), facts, strict=True)])
        for name, template in ((FIRST, vr.PLACE_FIRST), (LAST, vr.FULL))
    }


def sentences() -> list[vr.Facts]:
    return with_another_place(vr.draw_facts(TESTED, seed=9, part="test"), seed=5)


def experiment(two_places: Test = two_places, seed: int = 0, follow_up: bool = True) -> dict:
    """Ask W29's reader about two places, then one that also trained with the place first."""
    readers = {ONE_ORDER: w29.trained(seed)}
    if follow_up:
        readers[BOTH_ORDERS] = trained_on_both(seed)
    tested = sentences()
    result: dict = {"sentences": len(tested), "readers": {}, "examples": {}}
    swapped = {**EXAMPLE, "place": EXAMPLE["other"], "other": EXAMPLE["place"]}
    for name, reader in readers.items():
        ask = about_where(reader)
        result["readers"][name] = {
            "one place": one_place(ask),
            "two places": measure(two_places, ask, tested),
        }
        result["examples"][name] = {
            PLACE_FIRST.format(**one).strip(): ask(PLACE_FIRST, [one])[0]
            for one in (EXAMPLE, swapped)
        }
    if follow_up:
        result["probes"] = probes(two_places, tested)
    return result


# What we print and draw


def cells(shares: dict) -> str:
    """The three shares of one row, each with its interval."""
    found = []
    for kind in KINDS:
        low, high = (w29.percent(value) for value in shares[kind]["interval"])
        found.append(f"{w29.percent(shares[kind]['rate']):>5} {f'[{low}, {high}]':<13}")
    return "".join(found)


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = [
        f"{result['sentences']} sentences with two places, each asked twice",
        f"{'':<47}{'true place':<19}{'other place':<19}neither",
    ]
    for name, row in result["readers"].items():
        lines.append(f"Reader {name}")
        for order, shares in row["two places"].items():
            instead = shares.get("says most often instead")
            text = f"  two places, {f'true {order}':<33}{cells(shares)}"
            if instead:
                text += (
                    f"  most often *{instead['word']}*, {instead['times']} of {shares['answers']}"
                )
            lines.append(text)
        for order, right in row["one place"].items():
            low, high = map(w29.percent, right["interval"])
            lines.append(
                f"  one place, {order:<34}{w29.percent(right['rate']):>5} [{low}, {high}] right"
            )
        for sentence, word in result["examples"][name].items():
            lines.append(f"  {sentence} -> {word}")
    for name, row in result.get("probes", {}).items():
        lines.append(f"Linear probe that learned {name}")
        for order, shares in row.items():
            lines.append(f"  two places, {f'true {order}':<33}{cells(shares)}")
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Three shares per bar: the true place, the other place and neither."""
    readers = result["readers"]
    figure, axis = plt.subplots(figsize=(8.6, 0.9 + 1.75 * len(readers)), layout="constrained")
    colors = dict(zip(KINDS, (core.BLUE, core.ORANGE, core.GRID), strict=True))
    examples = {
        LAST: "Emma talked about the garden in the OFFICE.",
        FIRST: "In the OFFICE, Emma talked about the garden.",
    }
    y, ticks = 0.0, {}
    for index, (name, row) in enumerate(readers.items()):
        axis.text(0, y, f"Reader {name}", fontweight="bold", va="center", color=core.INK)
        old = w29.percent(row["one place"][FIRST]["rate"])
        axis.text(
            100,
            y,
            f"one place, named first: {old} right",
            ha="right",
            va="center",
            color=core.MUTED,
        )
        for order, example in examples.items():
            y += 1
            ticks[y], left = example, 0.0
            for kind in KINDS:
                value = 100 * row["two places"][order][kind]["rate"]
                axis.barh(y, value, left=left, height=0.72, color=colors[kind])
                if value >= 6:
                    ink = core.INK if kind == "neither" else "white"
                    label = w29.percent(value / 100)
                    if index == 0 and order == FIRST and value >= 12:
                        label += {
                            "true": " true",
                            "other": " the other place",
                            "neither": " neither",
                        }[kind]
                    axis.text(
                        left + value / 2, y, label, ha="center", va="center", color=ink, fontsize=10
                    )
                left += value
        y += 1.4
    axis.set_yticks(list(ticks), list(ticks.values()))
    axis.set_ylim(y - 0.8, -0.6)
    axis.set_xlim(0, 100)
    axis.set_xticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors.values()]
    names = ["the place where it happened", "the other place", "neither"]
    figure.legend(handles, names, loc="outside lower center", ncols=3, frameon=False)
    core.style(axis)
    axis.spines["bottom"].set_visible(False)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "Where did it happen? The answer when a sentence names two places")


# Is your function right?


def check(function: Test) -> None:
    given = [
        {"person": person, "verb": "left", "thing": "key", "place": place, "other": other}
        for person, place, other in (
            ("Emma", "office", "garden"),
            ("Tom", "park", "museum"),
            ("Anna", "office", "park"),
            ("Paul", "barn", "office"),
            ("Ruth", "cave", "lab"),
        )
    ]
    first = PLACE_FIRST

    def words(template: str) -> list[str]:
        return sorted(re.findall(r"\w+", template.lower()))

    def run(answer: Callable[[str, vr.Facts], str]) -> dict:
        """Run the test on a pretend reader whose answer is easy to predict."""
        templates: list[str] = []

        def ask(template: str, facts: list[vr.Facts]) -> list[str]:
            assert isinstance(template, str) and "{place}" in template and "{other}" in template, (
                "`ask` needs a template with both slots, {place} and {other}, and then a list of "
                "sentences."
            )
            templates.append(template)
            return [answer(template, fact) for fact in facts]

        mine = [dict(one) for one in given]
        found = function(ask, mine, first)
        assert mine == given, "Your function changed its sentences. Build new ones instead."
        used = set(templates)
        assert first in used, "Ask about the template you were given, too."
        assert len(used) == 2, f"Use two templates, one for each word order. You used {len(used)}."
        (last,) = used - {first}
        assert last.index("{other}") < last.index("{place}"), (
            "In your template the true place still comes first. {place} is where it happened, and "
            "{other} is the place that is only mentioned."
        )
        assert "in the {place}" in last.lower() and "in the {other}" not in last.lower(), (
            "Read your template with real words in it. It should say that it happened in {place}. "
            "The {other} is only talked about."
        )
        assert words(last) == words(first), (
            "Your template should use the same words as the other one. Then only the order differs."
        )
        assert last.startswith(" ") and last.endswith("."), (
            "Start your template with a space and end it with a full stop, like the other one."
        )
        assert set(found) == {FIRST, LAST} and all(
            set(found[one]) == set(KINDS) for one in found
        ), (
            'Return {"place first": shares, "place last": shares}, each with "true", "other" and '
            '"neither".'
        )
        return found

    def same(found: dict, wanted: dict[str, tuple[float, float, float]], message: str) -> None:
        for order, shares in wanted.items():
            for kind, value in zip(KINDS, shares, strict=True):
                assert abs(float(found[order][kind]) - value) < 1e-6, (
                    f"{message} For {order!r}, the share of {kind!r} should be {value:.2f}. "
                    f"Yours is {float(found[order][kind]):.2f}."
                )

    def last_place(template: str, fact: vr.Facts) -> str:
        return fact["place" if template.index("{place}") > template.index("{other}") else "other"]

    found = run(last_place)
    assert not (found[FIRST]["true"] == 1 and found[LAST]["other"] == 1), (
        'Something is swapped: either "place first" and "place last", or "true" and "other". '
        '"place first" belongs to the template you were given.'
    )
    same(
        found,
        {FIRST: (0, 1, 0), LAST: (1, 0, 0)},
        "This reader always names the last place in the sentence.",
    )
    same(
        run(lambda template, fact: "kitchen"),
        dict.fromkeys((FIRST, LAST), (0, 0, 1)),
        "This reader always says kitchen, which is in none of the sentences. That is neither place.",
    )
    same(
        run(lambda template, fact: "office" if "office" in fact.values() else "kitchen"),
        dict.fromkeys((FIRST, LAST), (0.3, 0.3, 0.4)),
        "This reader says office whenever the sentence has one. With the two places exchanged, "
        "that is right as often as it is wrong. Ask about every sentence in both versions.",
    )
    same(
        run(lambda template, fact: fact["place"] if fact["person"] in ("Emma", "Tom") else "tent"),
        dict.fromkeys((FIRST, LAST), (0.4, 0, 0.6)),
        "This reader knows two of the five people and says tent for the rest.",
    )


BROKEN = '''
def broken_two_places(ask, sentences, place_first):
    # An answer that isn't the true place must be the other one.
    place_last = " {person} talked about the {other} in the {place}."
    both = sentences + [{**s, "place": s["other"], "other": s["place"]} for s in sentences]
    found = {}
    for name, template in (("place first", place_first), ("place last", place_last)):
        said = ask(template, both)
        true = sum(word == s["place"] for word, s in zip(said, both)) / len(both)
        found[name] = {"true": true, "other": 1 - true, "neither": 0.0}
    return found
'''
BROKEN_RUN = "w29b.experiment(two_places=broken_two_places, follow_up=False)"


if __name__ == "__main__":
    core.command("W29b", experiment, summary, draw)
