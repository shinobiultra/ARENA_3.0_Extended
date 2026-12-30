"""W25's second exercise with a third C, in two models, two sentences and for new countries.

This run takes minutes, so it isn't in the notebook. C comes from the sentence that asks for the
capital, or from the one that asks for the language. It never sees a country that we test. At the end,
we ask the edited models for the capitals in two sentences that we didn't edit.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from matplotlib.figure import Figure

from . import gpt2_core as core
from . import w25b

# Model -> run -> sentence, seed. The second sentence is one that the model can answer. With seed 1,
# none of the twelve edited countries was edited with seed 0.
RUNS = {
    "GPT-2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("city", 0),
        "new countries": ("government", 1),
    },
    "SmolLM2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("called", 0),
        "new countries": ("government", 1),
    },
}
LANGUAGE = w25b.OTHERS["language"][0]
FROM_LANGUAGE = "C from the language question"


def asked_in(setup: w25b.Setup, sentences: Sequence[str]) -> dict[str, dict]:
    """Edit in one sentence, then ask for the capitals in others. Does the edited country get its new
    capital there, too, and do the other countries keep theirs?"""
    asked = {}
    for sentence in sentences:
        facts = [
            w25b.Fact(one, "capital", sentence.format(one), w25b.CAPITALS[one])
            for one in setup.tested
        ]
        texts = setup.texts([fact.prompt for fact in facts])
        asked[sentence] = facts, texts, setup.answers(texts.logits(), facts)
    rows: dict[str, dict] = {}
    for method, moment in {**setup.moments(), FROM_LANGUAGE: setup.moment_of(LANGUAGE)}.items():
        changes, rows[method] = setup.changes(moment), {}
        for sentence, (facts, texts, before) in asked.items():
            after = [setup.answers(texts.logits(change), facts) for change in changes]
            edits = list(zip(facts, setup.new, after))  # the edited countries come first
            rows[method][sentence] = {
                way: {
                    "other capitals": w25b.average(
                        [
                            w25b.side_effects(fact, new, facts, before[way], found[way])[
                                "same question"
                            ]
                            for fact, new, found in edits
                        ]
                    ),
                    "new capital": sum(
                        found[way][row] == new for row, (_, new, found) in enumerate(edits)
                    ),
                    "old capital": sum(
                        found[way][row] == fact.answer for row, (fact, _, found) in enumerate(edits)
                    ),
                }
                for way in w25b.WAYS
            }
    return rows


def one_run(name: str, sentence: str, seed: int, edits: int = w25b.EDITS) -> dict:
    setup = w25b.Setup(name, sentence, edits, seed)
    found = w25b.compare(
        setup,
        w25b.side_effects,
        {
            "plain": None,
            "C from the capital question": setup.moment_of(setup.template),
            FROM_LANGUAGE: setup.moment_of(LANGUAGE),
        },
    )
    del found["example"]
    found["edited countries"] = [fact.country for fact in setup.edited]
    if (sentence, seed) == ("government", 0):
        others = [text for text in w25b.SENTENCES.values() if text != setup.template]
        found["asked in other sentences"] = asked_in(setup, others)
    return found


@torch.no_grad()
def experiment(models: Sequence[str] = tuple(RUNS)) -> dict:
    """Edit twelve capitals in three ways, three times per model."""
    return {
        name: {run: one_run(name, *settings) for run, settings in RUNS[name].items()}
        for name in models
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, runs in result.items():
        for run, row in runs.items():
            methods = row["methods"]
            lines += [
                (
                    f"{name}, {run}: {row['sentence'].format('...')} ({row['known']} of "
                    f"{row['one-token pairs']} known, {row['edits']} edits)"
                ),
                *(
                    line
                    for way, title in w25b.TITLES.items()
                    for line in (f"Broken if {title}:", *w25b.damage(methods, way))
                ),
                w25b.after_no_failure(row["edits"]),
                "The new capital is the likeliest word of all: "
                + ", ".join(
                    f"{found['took hold']} of {row['edits']}" for found in methods.values()
                ),
                *w25b.own(methods),
                "",
            ]
            for method, asked in row.get("asked in other sentences", {}).items():
                for sentence, found in asked.items():
                    kind, words = (found[way] for way in w25b.WAYS)
                    lines.append(
                        f"  {method}, asked in {sentence.format('...')!r}: other capitals broken "
                        f"{w25b.share_broken(kind['other capitals'])} among capitals, "
                        f"{w25b.share_broken(words['other capitals'])} among all words. Among "
                        f"capitals, the new one wins {kind['new capital']} of {row['edits']} times "
                        f"and the old one {kind['old capital']}. Among all words, the new one wins "
                        f"{words['new capital']} of {row['edits']} times and the old one "
                        f"{words['old capital']}."
                    )
            lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The three edits with the prompts of the notebook."""
    return w25b.draw({name: runs["as in the notebook"] for name, runs in result.items()})


if __name__ == "__main__":
    core.command("W25_models", experiment, summary, draw)
