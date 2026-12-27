"""W23's recipe in two models: more objects, a limit on the push, another sentence, every layer.

This run takes minutes, so it isn't in the notebook.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w21b, w23b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

COUNT = 48
Objects = tuple[str, str] | None  # None asks about the slot
QUESTIONS: dict[str, Objects] = {"slot": None} | {" or ".join(pair): pair for pair in w23b.WORDS}
SHORT = dict(list(QUESTIONS.items())[:2])  # the slot and the first pair


def kept_in_range(run: w23b.Run) -> tuple[w23b.Run, w23b.Recipe]:
    """Allow no push along the active direction beyond what unpatched building prompts show."""
    seen: dict[str, Tensor] = {}

    def recipe(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict[str, Tensor]:
        parts = gpt2.mixed_direction(difference, gradient, output_matrix)
        seen["active"] = parts["active"]
        return parts

    def limited(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> w23b.Pairs:
        pairs = run(prompts, donors)
        if "active" not in seen:  # these are the building prompts
            seen["states"] = torch.cat([pairs.state, pairs.donor_state])
            return pairs

        def patched(state: Tensor) -> Tensor:
            natural = seen["states"] @ seen["active"]
            found = state @ seen["active"]
            allowed = found.clamp(natural.min(), natural.max())
            return pairs.patched(state + (allowed - found)[:, None] * seen["active"])

        return pairs._replace(patched=patched)

    return limited, recipe


def one_model(name: str, count: int = COUNT) -> dict:
    building, testing = (items[:count] for items in gpt2.deal(96, 96, seed=23))
    sets = building, testing

    def shift(objects: Objects, layer: int, sentence: str, limit: bool = False) -> dict:
        if name == "GPT-2":
            run = w23b.gpt2_run(layer, sentence)
        else:
            run = w23b.decoder_run(name, layer, sentence)
        if objects is None:
            run = w23b.about_the_slot(run, [*building, *testing])
        recipe = gpt2.mixed_direction
        if limit:
            run, recipe = kept_in_range(run)
        return w23b.ask(w23b.test_recipe, run, sets, objects or w23b.WORDS[0], recipe)

    layer, layers = w23b.LAYER[name], decoders.load(name).layers
    paper = {title: shift(pair, layer, gpt2.PAPER) for title, pair in QUESTIONS.items()}
    limited = {
        title: shift(pair, layer, gpt2.PAPER, limit=True)["mixed patch"]
        for title, pair in QUESTIONS.items()
    }
    everywhere = {
        title: [shift(pair, index, gpt2.PAPER)["mixed patch"]["mean"] for index in range(layers)]
        for title, pair in SHORT.items()
    }
    pairs = {}
    for pair in combinations(gpt2.THINGS, 2):
        found = shift(pair, layer, gpt2.PAPER)
        pairs[" or ".join(pair)] = {
            "whole prompt": found["whole prompt"]["mean"],
            "mixed patch": found["mixed patch"]["mean"],
        }
    return {
        "prompts": count,
        "layer": layer,
        "questions": paper,
        "kept in range": limited,
        "new sentence": {title: shift(pair, layer, gpt2.NEW) for title, pair in SHORT.items()},
        "every layer": everywhere,
        "every pair of objects": pairs,
    }


@torch.no_grad()
def experiment(models: Sequence[str] = ("GPT-2", "SmolLM2")) -> dict:
    """Ask the recipe about the slot and about three pairs of objects, in two models."""
    return {name: one_model(name) for name in models}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        lines += [
            f"{name}, MLP {row['layer']}, {row['prompts']} prompts. Shift of the margin (logits):",
            f"  {'the donor differs in':<22}"
            + "".join(f"{measure:>24}" for measure in (*w23b.MEASURES, "kept in range"))
            + f"{'right to wrong':>18}",
        ]
        for question, found in row["questions"].items():
            cells = [found[measure] for measure in w23b.MEASURES] + [row["kept in range"][question]]
            lines.append(
                f"  {question:<22}"
                + "".join(f"{w21b.shown(cell):>24}" for cell in cells)
                + f"{found['right to wrong']:>12} of {found['right before']}"
            )
        for question, found in row["new sentence"].items():
            lines.append(f"  {question}, new sentence: {w21b.shown(found['mixed patch'])}")
        for question, found in row["every layer"].items():
            far = sum(shift <= -1 for shift in found)
            lines.append(f"  {question}: at most -1.00 in {far} of {len(found)} layers")
        for measure in ("whole prompt", "mixed patch"):
            found = sorted(pair[measure] for pair in row["every pair of objects"].values())
            lines.append(
                f"  all {len(found)} pairs of objects, {measure}: "
                f"{w21b.signed(found[0])} to {w21b.signed(found[-1])}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The mixed patch in every layer, for the slot and for one pair of objects."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 3.2), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        for (question, shifts), color in zip(row["every layer"].items(), (core.BLUE, core.ORANGE)):
            axis.plot(
                range(len(shifts)), shifts, color=color, marker="o", markersize=4, label=question
            )
        axis.axhline(0, color=core.INK, linewidth=1)
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("MLP layer", color=core.MUTED, fontsize=10)
        core.style(axis, grid="y")
        axis.legend(frameon=False, fontsize=9.5, labelcolor=core.INK)
    axes[0][0].set_ylabel("Shift (logits)", color=core.MUTED, fontsize=10)
    return core.titled(figure, "The mixed patch in every layer")


if __name__ == "__main__":
    core.command("W23_models", experiment, summary, draw)
