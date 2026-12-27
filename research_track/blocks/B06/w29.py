"""W29: does an answer about a vector come from the part you asked about?

We train a small reader to answer three questions about a sentence from one vector. Then we
swap one word of the sentence at a time and watch whether the answer to "where" moves.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import vector_reader as vr

STEPS, SENTENCES, TESTED = 250, 2000, 200
WHERE = vr.KINDS.index("place")
EXAMPLE_THINGS = ("drink", "key", "sword")
# The reader trains on the first kind of sentence only.
SENTENCE_KINDS = {
    "place last": vr.FULL,
    "no place": vr.NO_PLACE,
    "place first": vr.PLACE_FIRST,
}
SWAPS = [
    (name, kind)
    for name, template in SENTENCE_KINDS.items()
    for kind in ("place", "thing", "person")
    if f"{{{kind}}}" in template
]
NEW_PLACE = "names the new place after a swap"
# Words put between the place and the full stop.
EXTRAS = (" today", " again", " too", " by accident")
# Where the reader misses the place. A linear probe tries there, too, after one of two trainings.
PROBED = {
    "place first": (vr.PLACE_FIRST, ""),
    "today": (vr.FULL, " today"),
    "by accident": (vr.FULL, " by accident"),
}
OWN, SAME = "probe, reader's own sentences", "probe, sentences of the same kind"
Probe = Callable[[Tensor], list[str]]
EXAMPLES = (
    (vr.FULL, ""),
    (vr.FULL, " today"),
    (vr.FULL, " by accident"),
    (vr.NO_PLACE, ""),
    (vr.PLACE_FIRST, ""),
)


def swap_test(ask: Callable[[list[dict]], list[str]], sentences: list[dict], slot: str) -> float:
    """Swap one word of every sentence and return the share of answers that change.

    Each sentence takes its new word from another sentence. It is never the word it already had.
    """
    swapped = []
    for i, sentence in enumerate(sentences):
        others = sentences[i + 1 :] + sentences[:i]
        new = next(other[slot] for other in others if other[slot] != sentence[slot])
        swapped.append({**sentence, slot: new})
    before, after = ask(sentences), ask(swapped)
    changed = [old != new for old, new in zip(before, after, strict=True)]
    return sum(changed) / len(changed)


def swapped(sentences: list[vr.Facts], slot: str) -> list[vr.Facts]:
    """The sentences that our own `swap_test` asks about after the swap."""
    asked: list[list[vr.Facts]] = []

    def ask(facts: list[vr.Facts]) -> list[str]:
        asked.append(facts)
        return [""] * len(facts)

    swap_test(ask, sentences, slot)
    return asked[-1]


SwapTest = Callable[[Callable[[list[dict]], list[str]], list[dict], str], float]


def count_swaps(
    swap_test: SwapTest, ask: Callable[[list[dict]], list[str]], group: list[vr.Facts], slot: str
) -> tuple[int, list[bool]]:
    """Count changes and, for place swaps, score the replacements the learner actually chose."""
    if slot != "place":
        return round(float(swap_test(ask, group, slot)) * len(group)), []

    # A swap can recreate another original. Identical facts give the same answer, so we can
    # set aside one copy per original, even if the learner asks about both lists in one call.
    originals = Counter(frozenset(fact.items()) for fact in group)
    hits = []

    def record(facts: list[dict]) -> list[str]:
        words = ask(facts)
        for fact, word in zip(facts, words, strict=True):
            key = frozenset(fact.items())
            if originals[key]:
                originals[key] -= 1
            else:
                hits.append(word == fact["place"])
        return words

    changed = round(float(swap_test(record, group, slot)) * len(group))
    # The notebook's deliberate mistake asks only about originals, so it has no new-place rate.
    if originals.total() or len(hits) not in (0, len(group)):
        raise ValueError("Ask about each original sentence and one swap per sentence.")
    return changed, hits


def rate(hits: Sequence[bool]) -> dict:
    count = len(hits)
    return {"rate": sum(hits) / count, "interval": core.wilson(sum(hits), count), "n": count}


@cache
def trained(seed: int) -> vr.Reader:
    """A reader that has seen the first kind of sentence only."""
    facts = vr.draw_facts(SENTENCES, seed=100)
    said = [vr.answers(vr.FULL, fact) for fact in facts]
    rows = list(zip(vr.write(vr.FULL, facts), said, strict=True))
    return vr.ready("W29-one-word-order", rows, STEPS, seed)


class Study:
    """One trained reader and everything we ask it."""

    def __init__(self, reader: vr.Reader) -> None:
        self.reader = reader
        self.prompts = vr.Prompts(list(vr.QUESTIONS.values()))
        self.facts = vr.draw_facts(TESTED, seed=9, part="test")

    def ask(self, template: str, facts: list[vr.Facts], extra: str = "") -> list[list[str]]:
        return self.reader.answer(self.prompts, vr.collect(vr.write(template, facts, extra)))[0]

    def right(self) -> dict:
        """How often each question gets the right answer, for sentences like the training ones."""
        said = self.ask(vr.FULL, self.facts)
        return {
            kind: rate([word == fact[kind] for word, fact in zip(row, self.facts, strict=True)])
            for kind, row in zip(vr.KINDS, said, strict=True)
        }

    def where(self, swap_test: SwapTest) -> dict:
        """What the reader says to "where", and how often one swapped word changes it."""
        found = {}
        for name, template in SENTENCE_KINDS.items():

            def ask(facts: list[dict], template=template) -> list[str]:
                return self.ask(template, facts)[WHERE]

            before = ask(self.facts)
            pairs = list(zip(before, self.facts, strict=True))
            row = found[name] = {
                "names the right place": rate([word == fact["place"] for word, fact in pairs]),
                "names the thing": rate([word == fact["thing"] for word, fact in pairs]),
                "names some place": rate([word in vr.PLACES for word in before]),
                "changes after another": {},
            }
            if name == "no place":
                del row["names the right place"]
            for kind in (kind for group, kind in SWAPS if group == name):
                changed, new = 0, []
                for group in vr.groups(self.facts, kind):
                    count, hits = count_swaps(swap_test, ask, group, kind)
                    changed += count
                    new.extend(hits)
                row["changes after another"][kind] = rate(
                    [i < changed for i in range(len(self.facts))]
                )
                if new:
                    row[NEW_PLACE] = rate(new)
        return found

    @torch.no_grad()
    def margins(self) -> dict:
        """How many times as likely as its best rival is the first answer to "where"?

        For this comparison we always take the next different word, wrapping around the list.
        A swap can wear down this lead without changing the answer.
        """
        found = {}
        for name, kind in SWAPS:
            leads = []
            for group in vr.groups(self.facts, kind):
                before, after = (
                    self.reader.scores(self.prompts, vr.collect(vr.write(SENTENCE_KINDS[name], f)))
                    for f in (group, swapped(group, kind))
                )
                answer = before[WHERE].argmax(-1, keepdim=True)
                rows = [scores[WHERE].log_softmax(-1) for scores in (before, after)]
                rivals = [row.scatter(1, answer, -torch.inf).amax(-1) for row in rows]
                own = [row.gather(1, answer)[:, 0] for row in rows]
                leads.append(torch.stack([a - b for a, b in zip(own, rivals, strict=True)]))
            medians = torch.cat(leads, dim=1).quantile(0.5, dim=1).exp().tolist()
            found.setdefault(name, {})[kind] = dict(zip(("before", "after"), medians, strict=True))
        return found

    def extras(self) -> dict:
        """Put a word or two between the place and the full stop. The place is still last noun."""
        found = {}
        for extra in EXTRAS:
            named = self.ask(vr.FULL, self.facts, extra)[WHERE]
            unnamed = self.ask(vr.NO_PLACE, self.facts, extra)[WHERE]
            pairs = zip(named, self.facts, strict=True)
            word, times = Counter(unnamed).most_common(1)[0]
            found[extra.strip()] = {
                "names the right place": rate([word == fact["place"] for word, fact in pairs]),
                "no place, says most often": {"word": word, "times": times, "n": len(unnamed)},
            }
        return found

    def controls(self) -> dict:
        """Three readings that should fail."""
        reader, (tokenizer, _) = self.reader, core.load()
        texts = vr.write(vr.FULL, self.facts)
        # A word can't see what comes after it, so this is its vector in the full sentence too.
        first = vr.collect([f" {fact['person']}" for fact in self.facts])
        plain = vr.Reader(vr.collect(texts))
        plain.mean, plain.scale, plain.matrix = reader.mean, 1.0, torch.eye(core.WIDTH)
        found = {}
        for name, answers in {
            "first word's vector": reader.answer(self.prompts, first)[0],
            "without the matrix": plain.answer(self.prompts, vr.collect(texts))[0],
        }.items():
            pairs = zip(answers[WHERE], self.facts, strict=True)
            found[name] = sum(word == fact["place"] for word, fact in pairs) / TESTED
        bare = self.prompts.scores.argmax(-1).tolist()
        found["question alone"] = [tokenizer.decode(i).strip() for i in bare]
        return found

    def probes(self) -> dict:
        """Is the place in the vector where the reader misses it?

        One linear probe learns from the reader's own sentences. Each of the other probes
        learns from one of the new sentence patterns. All probes choose among 38 places.
        """

        def fit(template: str, facts: list[vr.Facts], extra: str = "") -> Probe:
            states = vr.collect(vr.write(template, facts, extra))
            places = [fact["place"] for fact in facts]
            return vr.fit_probe(states, places, vr.choose_ridge(states, places))

        own = fit(vr.FULL, vr.draw_facts(SENTENCES, seed=100))
        known, found = vr.draw_facts(1000, seed=101), {}
        for name, (template, extra) in PROBED.items():
            states = vr.collect(vr.write(template, self.facts, extra))
            found[name] = {
                label: rate(
                    [a == b["place"] for a, b in zip(probe(states), self.facts, strict=True)]
                )
                for label, probe in {
                    OWN: own,
                    SAME: fit(template, known, extra),
                }.items()
            }
        return found

    def examples(self) -> dict:
        """What the reader says to "where" for one sentence, arranged in five ways."""
        fact = {"person": "Emma", "verb": "left", "place": "office"}
        facts = [{**fact, "thing": thing} for thing in EXAMPLE_THINGS]
        return {
            vr.write(template, [{**fact, "thing": "X"}], extra)[0].strip(): self.ask(
                template, facts, extra
            )[WHERE]
            for template, extra in EXAMPLES
        }


def most_common(facts: list[vr.Facts]) -> dict:
    """The best score for "where" without looking at the vector: always name the same place."""
    word, times = Counter(fact["place"] for fact in facts).most_common(1)[0]
    return {"word": word, "rate": times / len(facts)}


def experiment(
    swap_test: SwapTest = swap_test, seeds: Sequence[int] = (0,), follow_up: bool = True
) -> dict:
    """Swap the person, the thing or the place and ask a trained reader where it happened."""
    studies = [Study(trained(seed)) for seed in seeds]
    first = studies[0]
    result: dict = {
        "readers": [{"right": study.right(), "where": study.where(swap_test)} for study in studies]
    }
    if follow_up:
        result |= {
            "extra words": [study.extras() for study in studies],
            "controls": first.controls(),
            "linear probes": first.probes(),
            "examples": first.examples(),
            "times as likely as its best rival": [study.margins() for study in studies],
            "always the same place": most_common(first.facts),
        }
    return result


def percent(value: float) -> str:
    """Whole percent. Only a rate of exactly 0 or 1 is printed as 0% or 100%."""
    if 0 < value < 0.01:
        return "<1%"
    if 0.99 < value < 1:
        return ">99%"
    return f"{round(100 * value)}%"


def times(value: float) -> str:
    return f"{value:,.3g}" if value >= 0.001 else "<0.001"


def line(name: str, cells: Sequence[dict | float]) -> str:
    """One row of a table, with a column for each reader and the interval of the first."""
    values = [cell["rate"] if isinstance(cell, dict) else cell for cell in cells]
    text = f"  {name:<45}" + "".join(f"{percent(value):>10}" for value in values)
    if isinstance(cells[0], dict):
        low, high = cells[0]["interval"]
        text += f"   {percent(low)} to {percent(high)}"
    return text


def heading(count: int) -> str:
    heads = "".join(f"{f'reader {i + 1}':>10}" for i in range(count))
    return f"{heads}   95% interval, reader 1"


def is_later(sentence: str) -> bool:
    """Does this example answer a question that the guide asks after the first printout?"""
    return any(extra in sentence for extra in EXTRAS)


def example_table(examples: dict) -> list[str]:
    things = "".join(f"{thing:>12}" for thing in EXAMPLE_THINGS)
    return [f"{'Where did it happen? (reader 1)':<46}{things}"] + [
        f"  {sentence:<44}" + "".join(f"{word:>12}" for word in words)
        for sentence, words in examples.items()
    ]


def summary(result: dict) -> str:
    """Every number behind the figure, then real sentences and answers."""
    readers, count = result["readers"], len(result["readers"])
    heads = heading(count)
    lines = [f"{'Right answers, place last':<47}{heads}"]
    lines += [line(kind, [reader["right"][kind] for reader in readers]) for kind in vr.KINDS]
    lines += ["", f"{'The answer to where changes':<47}{heads}"]
    for name, kind in SWAPS:
        cells = [reader["where"][name]["changes after another"][kind] for reader in readers]
        lines.append(line(f"{name}, another {kind}", cells))
    lines += ["", f"{'What the reader says to where':<47}{heads}"]
    excluded = False
    for name in SENTENCE_KINDS:
        for said in readers[0]["where"][name]:
            if not said.startswith("names"):
                continue
            cells = [reader["where"][name][said] for reader in readers]
            lines.append(line(f"{name}, {said}", cells))
            if said == NEW_PLACE:
                totals = [
                    reader["where"][name]["changes after another"]["place"]["n"]
                    for reader in readers
                ]
                scores = [f"{round(c['rate'] * c['n'])}/{c['n']}" for c in cells]
                for label, values in (
                    ("correct / swaps scored", scores),
                    ("swaps checked for a change", totals),
                ):
                    lines.append(f"    {label:<43}" + "".join(f"{x:>10}" for x in values))
                excluded |= any(c["n"] < n for c, n in zip(cells, totals, strict=True))
    if excluded:
        lines.append("  The smaller counts omit swaps that recreate an original sentence.")
    if "extra words" not in result:
        return "\n".join(lines)
    lines += [
        "",
        "The first answer to where is how many times as likely as its best rival? (median)",
        "  Reference swaps always take the next different word, wrapping around each list.",
    ]
    lines.append(f"  {'':<44}" + f"{'before':>12}{'after':>10}" * count)
    for name, kind in SWAPS:
        rows = [found[name][kind] for found in result["times as likely as its best rival"]]
        cells = "".join(f"{times(row['before']):>12}{times(row['after']):>10}" for row in rows)
        lines.append(f"  {f'{name}, another {kind}':<44}{cells}")
    controls, same = result["controls"], result["always the same place"]
    lines += ["", "Checks, reader 1"]
    lines.append(line(f"where is right, always say {same['word']}", [same["rate"]]))
    for name in ("first word's vector", "without the matrix"):
        lines.append(line(f"where is right, {name}", [controls[name]]))
    lines.append(f"  GPT-2 with each question alone says {', '.join(controls['question alone'])}")
    first = {text: words for text, words in result["examples"].items() if not is_later(text)}
    return "\n".join([*lines, "", *example_table(first)])


def more(result: dict) -> str:
    """What the guide asks about later: words after the place, and a probe."""
    extras, probes = result["extra words"], result["linear probes"]
    lines = [f"{'Names the right place, place last, plus':<47}{heading(len(extras))}"]
    for extra in extras[0]:
        cells = [found[extra]["names the right place"] for found in extras]
        lines.append(line(f"... in the office {extra}.", cells))
    lines += ["", "Most common answer to where, no place named"]
    for extra in extras[0]:
        said = [found[extra]["no place, says most often"] for found in extras]
        cells = "".join(f"{f'{x["word"]}, {x["times"]} of {x["n"]}':>22}" for x in said)
        lines.append(f"  {f'Emma left the drink {extra}.':<44}{cells}")
    later = {text: words for text, words in result["examples"].items() if is_later(text)}
    lines += ["", *example_table(later), "", f"{'Names the right place':<47}{OWN:>34}{SAME:>34}"]
    for name, row in probes.items():
        cells = [
            f"{percent(one['rate'])}, {round(one['rate'] * one['n'])} of {one['n']}"
            for one in row.values()
        ]
        lines.append(f"  {name:<45}" + "".join(f"{cell:>34}" for cell in cells))
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How often the answer to "where" changes after each swap."""
    figure, axis = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
    examples = {
        "place last": ("Emma left the drink in the office.", "like the training sentences"),
        "no place": ("Emma left the drink.", "no place to report"),
        "place first": ("In the office, Emma left the drink.", "the place comes first"),
    }
    y, ticks = 0.0, {}
    for name, (example, note) in examples.items():
        axis.text(0, y, example, color=core.INK, fontweight="bold", va="center")
        axis.text(108, y, note, color=core.MUTED, ha="right", va="center")
        for kind in (kind for group, kind in SWAPS if group == name):
            y += 1
            ticks[y] = f"another {kind}"
            rows = [
                reader["where"][name]["changes after another"][kind] for reader in result["readers"]
            ]
            values = [100 * row["rate"] for row in rows]
            low, high = (100 * x for x in rows[0]["interval"])
            axis.barh(y, values[0], height=0.7, color=core.BLUE if kind == "place" else core.ORANGE)
            axis.plot([low, high], [y, y], color=core.INK, linewidth=1.3)
            for value in values[1:]:
                axis.plot(value, y, "o", color="white", markeredgecolor=core.INK, markersize=6)
            axis.text(
                max(high, *values) + 2, y, percent(values[0] / 100), va="center", color=core.INK
            )
        y += 1.5
    axis.set_yticks(list(ticks), list(ticks.values()))
    axis.set_ylim(y - 0.8, -0.7)
    axis.set_xlim(0, 112)
    axis.set_xticks(range(0, 101, 25))
    second = ", with a second reader as a circle" if len(result["readers"]) > 1 else ""
    axis.set_xlabel(f'The answer to "where" changes (%){second}', color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, 'Swap one word of the sentence. Does the answer to "where" change?')


def try_sentences(*texts: str, seed: int = 0) -> None:
    """What the reader says to "where" after any sentence of yours. It should end in a full stop."""
    states = vr.collect([f" {text.strip()}" for text in texts])
    said, chance = trained(seed).answer(vr.Prompts([vr.QUESTIONS["place"]]), states)
    for text, word, value in zip(texts, said[0], chance[0].tolist(), strict=True):
        print(f"{text.strip()}  ->  {word}, {percent(value)}")


def check(function: SwapTest) -> None:
    slots = ("person", "verb", "thing", "place")
    rows = (
        "Emma left key office",
        "Emma left key park",
        "Tom kept hat park",
        "Anna kept hat office",
        "Tom hid drink office",
    )
    sentences = [dict(zip(slots, row.split(), strict=True)) for row in rows]
    asked: list[dict] = []
    skipped: list[dict] = []

    def share(answer: Callable[[dict], str], slot: str, originals: list[dict] = sentences) -> float:
        """Run the test on a pretend reader whose answer is easy to predict."""

        def ask(sentences: list[dict]) -> list[str]:
            for sentence in sentences:
                assert set(sentence) == set(slots), "Every sentence you ask about needs all words."
                asked.append(dict(sentence))
            return [answer(sentence) for sentence in sentences]

        given = [dict(sentence) for sentence in originals]
        found = function(ask, given, slot)
        assert given == originals, (
            "Your function changed the sentences it was given. Build new ones instead."
        )
        assert not isinstance(found, (list, tuple)), "Return one number, not one per sentence."
        assert 0 <= float(found) <= 1, f"Return a share between 0 and 1. Yours is {found}."
        return float(found)

    swaps = [slot for slot in slots if slot != "verb"]
    for slot in swaps:
        asked.clear()
        same = share(lambda sentence, slot=slot: sentence[slot], slot)
        rest = {
            other: share(lambda sentence, other=other: sentence[other], slot)
            for other in slots
            if other != slot
        }
        assert not (same == 0 and set(rest.values()) == {1.0}), (
            "This is the share of answers that stay the same. Return the share that changes."
        )
        for other, value in rest.items():
            assert value == 0, (
                f"We asked you to swap the {slot}, but the {other} changed too. "
                "Give each sentence one new word and keep the rest."
            )
        assert same == 1, (
            f"Some sentences kept their own {slot}. Take the word from a sentence that has "
            "another one."
        )
        known = {sentence[slot] for sentence in sentences}
        assert {sentence[slot] for sentence in asked} <= known, (
            f"Take the new {slot} from one of the other sentences."
        )
        skipped += [sentence for sentence in sentences if sentence not in asked]
        for sentence in asked:
            assert any({**one, slot: sentence[slot]} == sentence for one in sentences), (
                f"Change only the {slot}. You asked about {' '.join(sentence.values())!r}, and no "
                "sentence has those other words."
            )
    shouted = share(lambda x: x["thing"].upper(), "thing")
    assert shouted == 1, (
        "Compare each answer with the answer before the swap, not with the new word. An answer can "
        "change without naming that word."
    )
    assert not skipped, (
        "Ask about the sentences as they are, too. Those are the answers before the swap."
    )
    # These two sentences differ only in place. Each is the other's only possible swap.
    asked.clear()
    pair = sentences[:2]
    changed = share(lambda row: row["place"], "place", pair)
    assert len(asked) == 4 and all(asked.count(row) == 2 for row in pair), (
        "Ask once for each original and each swap, even when a swap recreates an original. "
        "These two sentences trade places, so each must reach the reader twice."
    )

    assert changed == 1, "The reader names each new place. Both answers should change."

    # Each of these readers names the swapped word in some sentences and never moves in the rest.
    for slot, other, words in (
        ("person", "thing", ("hat",)),
        ("thing", "person", ("Emma",)),
        ("place", "verb", ("left", "kept")),
    ):
        mixed = share(
            lambda x, slot=slot, other=other, words=words: x[slot] if x[other] in words else "no",
            slot,
        )
        count = sum(sentence[other] in words for sentence in sentences)
        assert abs(mixed - count / 5) < 1e-6, (
            f"Here {count} of 5 answers change after another {slot}, so the share should be "
            f"{count / 5:.2f}. Yours is {mixed:.2f}."
        )


BROKEN = '''
def broken_swap_test(ask, sentences, slot):
    # The next sentence usually has another word in this slot anyway, so compare with that one.
    before = ask(sentences)
    after = before[1:] + before[:1]
    return sum(old != new for old, new in zip(before, after)) / len(before)
'''
BROKEN_RUN = "w29.experiment(swap_test=broken_swap_test, seeds=(0,), follow_up=False)"


if __name__ == "__main__":
    vr.command("W29", experiment, summary, draw, more)
