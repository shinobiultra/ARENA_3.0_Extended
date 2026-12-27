"""W29, second exercise: with two places in one sentence, which one does the reader name?

W29's reader fails when the place comes first. It may be lost, or it may name whatever place stands
right before the full stop. Two places in one sentence can tell. Then we repair the reader twice,
first with both word orders and then with two places, and ask again.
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
PLACE_FIRST = " In the {place}, {person} {verb} the {other}."
PLACE_LAST = " {person} {verb} the {other} in the {place}."
FIRST, LAST = "place first", "place last"
KINDS = "true", "other", "neither"
ONE_ORDER, BOTH_ORDERS = "trained on one word order", "trained on both word orders"
TWO_PLACES = "trained on two places (talked about), too"
# Three kinds of sentence with two places: words before the full stop, and the verb. The first two
# readers never saw the verb *talked about*. Without a verb here, each sentence has one they know.
TALKED = "talked about"
CHANGES = {
    "talked about": ("", TALKED),
    "talked about, then today": (" today", TALKED),
    "a known verb": ("", None),
}
AS_IT_IS, TODAY, KNOWN_VERB = CHANGES
EXAMPLE = {"person": "Emma", "verb": "left", "place": "office", "other": "garden"}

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
    place_last = " {person} {verb} the {other} in the {place}."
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
    """Put a second place where the thing was, drawn at random."""
    rng = random.Random(seed)
    return [
        {
            **{slot: fact[slot] for slot in ("person", "verb", "place")},
            "other": rng.choice([word for word in vr.PLACES if word != fact["place"]]),
        }
        for fact in facts
    ]


def pair(fact: vr.Facts) -> frozenset[str]:
    return frozenset((fact["place"], fact["other"]))


def sentences() -> list[vr.Facts]:
    """The test sentences."""
    return with_another_place(vr.draw_facts(TESTED, seed=9, part="test"), seed=5)


def known(count: int, seed: int) -> list[vr.Facts]:
    """What *people talked about*, to learn from. No test sentence has the same two places."""
    tested = {pair(fact) for fact in sentences()}
    facts = with_another_place(vr.draw_facts(2 * count, seed=seed), seed=6)
    kept = [{**fact, "verb": TALKED} for fact in facts if pair(fact) not in tested][:count]
    assert len(kept) == count and not tested & {pair(fact) for fact in kept}
    return kept


Rows = list[tuple[str, list[str]]]


def rows(both_orders: bool) -> Rows:
    """W29's training sentences. With `both_orders`, every second one has its place first."""
    found = []
    for index, fact in enumerate(vr.draw_facts(w29.SENTENCES, seed=100)):
        template = vr.PLACE_FIRST if both_orders and index % 2 else vr.FULL
        found.append((vr.write(template, [fact])[0], vr.answers(template, fact)))
    return found


def rows_with_two_places() -> Rows:
    """The same sentences in both orders, but every second one now has two places."""
    found, two = rows(both_orders=True), known(w29.SENTENCES // 2, seed=101)
    for index, fact in enumerate(two):
        template = (PLACE_LAST, PLACE_FIRST)[index % 2]
        text = vr.write(template, [fact])[0]
        # Replace sentences 2 and 3 of every four: one with the place last and one with it first.
        # They name no thing, so the right answer about the thing is *unknown*.
        found[4 * (index // 2) + 2 + index % 2] = (text, vr.answers(template, fact))
    return found


@cache
def trained_on_both(seed: int) -> vr.Reader:
    """The reader of W29 with as many sentences and steps, in two word orders."""
    return vr.ready("W29b-both-word-orders", rows(both_orders=True), w29.STEPS, seed)


@cache
def trained_on_two_places(seed: int) -> vr.Reader:
    """Again as many sentences and steps, but half of the sentences have two places."""
    return vr.ready("W29b-two-places", rows_with_two_places(), w29.STEPS, seed)


def about_where(reader: vr.Reader, ending: str = "", verb: str | None = None) -> Ask:
    """Turn a reader into a function that writes sentences and asks "where"."""
    prompts = vr.Prompts([vr.QUESTIONS["place"]])

    def ask(template: str, facts: list[dict]) -> list[str]:
        if verb:
            facts = [{**fact, "verb": verb} for fact in facts]
        (said,), _ = reader.answer(prompts, vr.collect(vr.write(template, facts, ending)))
        return said

    return ask


def probe(texts: list[str], places: list[str]) -> Callable[[str | None], Ask]:
    """A linear probe instead of a reader. It learns to name the place from these sentences."""
    predict = vr.fit_probe(vr.collect(texts), places)

    def with_verb(verb: str | None) -> Ask:
        return lambda template, facts: predict(
            vr.collect(
                vr.write(template, [fact | ({"verb": verb} if verb else {}) for fact in facts])
            )
        )

    return with_verb


def probes(two_places: Test, tested: list[vr.Facts]) -> dict:
    """Is the true place in the vector? One probe learns from W29's sentences, one from ours."""
    learned, two = rows(both_orders=False)[:1000], known(1000, seed=101)
    texts = [
        vr.write((PLACE_FIRST, PLACE_LAST)[index % 2], [fact])[0] for index, fact in enumerate(two)
    ]
    found = {
        "from W29's sentences": probe([text for text, _ in learned], [a[2] for _, a in learned]),
        "from sentences with two places": probe(texts, [fact["place"] for fact in two]),
    }
    return {
        name: {
            change: measure(two_places, ask(CHANGES[change][1]), tested)
            for change in (AS_IT_IS, KNOWN_VERB)
        }
        for name, ask in found.items()
    }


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
            same = one["person"], one["verb"], *sorted((one["place"], one["other"]))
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


def study(reader: vr.Reader, two_places: Test, tested: list[vr.Facts]) -> dict:
    """Everything we ask one reader."""
    found: dict = {
        "one place": one_place(about_where(reader)),
        "one place, talked about": one_place(about_where(reader, verb=TALKED)),
    }
    for name, (ending, verb) in CHANGES.items():
        found[name] = measure(two_places, about_where(reader, ending, verb), tested)
    return found


def experiment(two_places: Test = two_places, seed: int = 0, follow_up: bool = True) -> dict:
    """Ask W29's reader about two places, then two readers with more kinds of training sentences."""
    readers = {ONE_ORDER: w29.trained(seed)}
    if follow_up:
        readers |= {BOTH_ORDERS: trained_on_both(seed), TWO_PLACES: trained_on_two_places(seed)}
    tested = sentences()
    result: dict = {"sentences": len(tested), "readers": {}, "examples": {}}
    swapped = {**EXAMPLE, "place": EXAMPLE["other"], "other": EXAMPLE["place"]}
    for name, reader in readers.items():
        result["readers"][name] = study(reader, two_places, tested)
        result["examples"][name] = {
            vr.write(PLACE_FIRST, [one | ({"verb": verb} if verb else {})], ending)[0].strip(): (
                about_where(reader, ending, verb)(PLACE_FIRST, [one])[0]
            )
            for ending, verb in CHANGES.values()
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
        for change in CHANGES:
            for order, shares in row[change].items():
                text = f"  {f'{change}, true {order}':<45}{cells(shares)}"
                if instead := shares.get("says most often instead"):
                    text += (
                        f"  most often *{instead['word']}*, "
                        f"{instead['times']} of {shares['answers']}"
                    )
                lines.append(text)
        for test in ("one place", "one place, talked about"):
            for order, right in row[test].items():
                low, high = map(w29.percent, right["interval"])
                lines.append(
                    f"  {f'{test}, {order}':<45}{w29.percent(right['rate']):>5} [{low}, {high}] right"
                )
        for sentence, word in result["examples"][name].items():
            lines.append(f"  {sentence} -> {word}")
    for name, row in result.get("probes", {}).items():
        lines.append(f"Linear probe that learned {name}")
        for change, orders in row.items():
            for order, shares in orders.items():
                lines.append(f"  {f'{change}, true {order}':<45}{cells(shares)}")
    return "\n".join(lines)


EXAMPLES = {
    (AS_IT_IS, LAST): "Emma talked about the garden in the OFFICE.",
    (AS_IT_IS, FIRST): "In the OFFICE, Emma talked about the garden.",
    (TODAY, FIRST): "In the OFFICE, Emma talked about the garden today.",
    (KNOWN_VERB, FIRST): "In the OFFICE, Emma left the garden.",
}
SHOWN = {
    ONE_ORDER: list(EXAMPLES),
    BOTH_ORDERS: [(AS_IT_IS, FIRST), (KNOWN_VERB, FIRST)],
    TWO_PLACES: [(AS_IT_IS, FIRST), (KNOWN_VERB, FIRST)],
}


def draw(result: dict) -> Figure:
    """Three shares per bar: the true place, the other place and neither."""
    readers = result["readers"]
    count = sum(len(SHOWN[name]) for name in readers)
    height = 1.1 + 0.52 * count + 0.55 * len(readers)
    figure, axis = plt.subplots(figsize=(8.8, height), layout="constrained")
    colors = dict(zip(KINDS, (core.BLUE, core.ORANGE, core.GRID), strict=True))
    y, ticks = 0.0, {}
    for name, row in readers.items():
        axis.text(0, y, f"Reader {name}", fontweight="bold", va="center", color=core.INK)
        for change, order in SHOWN[name]:
            y += 1
            ticks[y], left = EXAMPLES[change, order], 0.0
            for kind in KINDS:
                value = 100 * row[change][order][kind]["rate"]
                axis.barh(y, value, left=left, height=0.72, color=colors[kind])
                if value >= 6:
                    ink = core.INK if kind == "neither" else "white"
                    label = w29.percent(value / 100)
                    axis.text(
                        left + value / 2, y, label, ha="center", va="center", color=ink, fontsize=10
                    )
                left += value
        y += 1.3
    axis.set_yticks(list(ticks), list(ticks.values()))
    axis.set_ylim(y - 0.7, -0.6)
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
        {"person": person, "verb": verb, "place": place, "other": other}
        for person, verb, place, other in (
            ("Emma", "left", "office", "garden"),
            ("Tom", "saw", "park", "museum"),
            ("Anna", "left", "office", "park"),
            ("Paul", "kept", "barn", "office"),
            ("Ruth", "saw", "cave", "lab"),
        )
    ]
    first = PLACE_FIRST

    def as_row(fact: vr.Facts) -> tuple:
        return tuple(sorted(fact.items()))

    exchanged = [{**one, "place": one["other"], "other": one["place"]} for one in given]
    wanted_rows = Counter(map(as_row, [*given, *exchanged]))

    def words(template: str) -> list[str]:
        return sorted(re.findall(r"\w+", template.lower()))

    def run(answer: Callable[[str, vr.Facts], str]) -> dict:
        """Run the test on a pretend reader whose answer is easy to predict."""
        templates: list[str] = []
        seen: dict[str, Counter] = {}

        def ask(template: str, facts: list[vr.Facts]) -> list[str]:
            assert isinstance(template, str) and "{place}" in template and "{other}" in template, (
                "`ask` needs a template with both slots, {place} and {other}, and then a list of "
                "sentences."
            )
            templates.append(template)
            seen.setdefault(template, Counter()).update(map(as_row, facts))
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
            "The {other} is only what the person left, saw or found."
        )
        assert words(last) == words(first), (
            "Your template should use the same words as the other one. Then only the order differs."
        )
        assert last.startswith(" ") and last.endswith("."), (
            "Start your template with a space and end it with a full stop, like the other one."
        )
        for asked in seen.values():
            assert not set(asked) - set(wanted_rows), (
                "You asked about a sentence that isn't in the list, in either version. Exchange "
                "the two places and keep everything else."
            )
            assert not set(wanted_rows) - set(asked), (
                "Ask about every sentence in both versions, with both templates."
            )
            assert asked == wanted_rows, (
                "Ask about each version of a sentence once per template, not several times."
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
    place_last = " {person} {verb} the {other} in the {place}."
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
    vr.command("W29b", experiment, summary, draw)
