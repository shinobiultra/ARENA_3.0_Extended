"""W25's second exercise in two models, with 24 edits, a second sentence and other new capitals.

This run takes minutes, so it isn't in the notebook. For every edit it also asks for the capital in
two other sentences: did we change a fact or a sentence?
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import w25b

EDITS = 24
RUNS = {  # model -> run -> sentence, seed. The second sentence is one that the model can answer.
    "GPT-2": {
        "main": ("government", 0),
        "second sentence": ("city", 0),
        "second seed": ("government", 1),
    },
    "SmolLM2": {
        "main": ("government", 0),
        "second sentence": ("called", 0),
        "second seed": ("government", 1),
    },
}


def one_run(name: str, sentence: str, seed: int, edits: int = EDITS) -> dict:
    """One table, plus the share of edits that also hold in two other sentences."""
    setup = w25b.Setup(name, sentence, edits, seed)
    moments = setup.moments()
    found: dict[str, Any] = w25b.compare(setup, w25b.side_effects, moments)
    del found["example"]
    others = [text for key, text in w25b.SENTENCES.items() if key != sentence]
    asked = [setup.texts([text.format(fact.country) for fact in setup.edited]) for text in others]
    before = [setup.next_words(texts) for texts in asked]
    for method, protect in moments.items():
        hits = {"asked": 0, "new capital": 0, "old capital": 0}
        changes = setup.changes(protect)
        for row, (fact, new) in enumerate(zip(setup.edited, setup.new, strict=True)):
            for texts, words in zip(asked, before, strict=True):
                if words[row] != fact.answer:  # the model never knew it in this sentence
                    continue
                after = setup.next_words(texts, changes[row])[row]
                hits["asked"] += 1
                hits["new capital"] += after == new
                hits["old capital"] += after == fact.answer
        found["methods"][method]["other sentences"] = hits
    capitals = range(len(setup.tested))
    keys: Tensor = setup.asked.keys[list(capitals), [setup.place(row) for row in capitals]]
    unit = keys / keys.norm(dim=1, keepdim=True)
    cosine = unit @ unit.T
    count = len(cosine)
    found["cosine between two countries"] = ((cosine.sum() - count) / (count * (count - 1))).item()
    return found


@torch.no_grad()
def experiment(models: Sequence[str] = tuple(RUNS)) -> dict:
    """Edit 24 capitals in three ways, three times per model."""
    return {
        name: {run: one_run(name, *settings) for run, settings in RUNS[name].items()}
        for name in models
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, runs in result.items():
        for run, row in runs.items():
            lines += [
                (
                    f"{name}, {run}: {row['sentence'].format('...')} "
                    f"({row['known']} of {row['one-token pairs']} known, {row['edits']} edits, "
                    f"cosine {row['cosine between two countries']:.2f})"
                ),
            ]
            for way in w25b.WAYS:
                lines.append(
                    f"  {way:<26}{'size':>5}" + "".join(f"{group:>19}" for group in w25b.GROUPS)
                )
                for method, found in row["methods"].items():
                    cells = (w25b.percent(found["broken"][way][group]) for group in w25b.GROUPS)
                    lines.append(
                        f"  {method:<26}{found['size']:>5.1f}"
                        + "".join(f"{one:>19}" for one in cells)
                    )
                broken = next(iter(row["methods"].values()))["broken"][way]
                lines.append(
                    f"  {'facts counted':<31}"
                    + "".join(f"{broken[group]['counted']:>19}" for group in w25b.GROUPS)
                )
            for method, found in row["methods"].items():
                hits, arrives = found["other sentences"], found["arrives"].values()
                lines.append(
                    f"  {method}: new capital on top in {found['took hold']} of {row['edits']}, in "
                    f"other sentences {hits['new capital']} of {hits['asked']}. Arrives at "
                    + ", ".join(f"{100 * share:.0f}%" for share in arrives)
                    + f". Minus plain {w25b.points(found['other capitals, minus plain'])}. "
                    + f"Took over from a language or continent: {found['took over from a language or continent']}"
                )
            lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    return w25b.draw({name: runs["main"] for name, runs in result.items()})


if __name__ == "__main__":
    core.command("W25_models", experiment, summary, draw)
