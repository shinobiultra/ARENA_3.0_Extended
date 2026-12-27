"""W23's recipe in two models: every pair of objects, a limit on the push, and what cancels.

This run takes minutes, so it isn't in the notebook.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_circuits as gpt2
from . import gpt2_core as core
from . import w21b, w23b

COUNT = 48


def kept_in_range(run: w23b.Run) -> tuple[w23b.Run, w23b.Recipe]:
    """Allow no push along the active direction beyond what unpatched building prompts show. The
    first call to `run` has to be the one with the building prompts."""
    seen: dict[str, Tensor] = {}

    def recipe(difference: Tensor, gradient: Tensor, output_matrix: Tensor) -> dict[str, Tensor]:
        parts = gpt2.mixed_direction(difference, gradient, output_matrix)
        seen["active"] = parts["active"]
        return parts

    def limited(prompts: list[gpt2.Item], donors: list[gpt2.Item]) -> w23b.Pairs:
        pairs = run(prompts, donors)
        seen.setdefault("states", torch.cat([pairs.state, pairs.donor_state]))

        def patched(state: Tensor) -> Tensor:
            natural = seen["states"] @ seen["active"]
            found = state @ seen["active"]
            allowed = found.clamp(natural.min(), natural.max())
            return pairs.patched(state + (allowed - found)[:, None] * seen["active"])

        return pairs._replace(patched=patched)

    return limited, recipe


def later_layers_held(pair: tuple[str, str], items: list[gpt2.Item]) -> dict:
    """Swap the object in GPT-2's MLP 8 only, and keep the output of every later layer. If a later
    layer cancels what MLP 8 says about the object, it shows up here."""
    prompts, donors = (
        gpt2.Batch(
            [
                gpt2.Item(item.names, item.slot, item.place, pair[item.slot ^ turn])
                for item in items
            ],
            gpt2.PAPER,
        )
        for turn in (0, 1)
    )
    layer = w23b.LAYER["GPT-2"]
    change = donors.trace.mlp[layer] - prompts.trace.mlp[layer]
    _, model = gpt2.load()
    written = change @ model.transformer.h[layer].mlp.c_proj.weight
    shift = prompts.margin(prompts.trace.resid + written) - prompts.clean
    return {**w21b.mean_and_interval(shift), "size": shift.abs().mean().item()}


def one_model(name: str, count: int = COUNT) -> dict:
    run = w23b.gpt2_run() if name == "GPT-2" else w23b.decoder_run(name)
    building, testing = (items[:count] for items in gpt2.deal(96, 96, seed=23))
    sets, slot = (building, testing), w23b.about_the_slot(run, [*building, *testing])
    pairs = {
        " or ".join(pair): w23b.ask(w23b.test_recipe, run, sets, pair)
        for pair in combinations(gpt2.THINGS, 2)
    }
    limited = {}
    for title, asked, pair in (
        ("slot", slot, w23b.WORDS[0]),
        *((" or ".join(pair), run, pair) for pair in w23b.WORDS),
    ):
        inside, recipe = kept_in_range(asked)
        found = w23b.ask(w23b.test_recipe, inside, sets, pair, recipe)
        limited[title] = {**found["mixed patch"], "right to wrong": found["right to wrong"]}
    held = {
        " or ".join(pair): later_layers_held(pair, testing)
        for pair in w23b.WORDS
        if name == "GPT-2"
    }
    return {
        "prompts": count,
        "layer": w23b.LAYER[name],
        "slot": w23b.ask(w23b.test_recipe, slot, sets, w23b.WORDS[0]),
        "pairs of objects": pairs,
        "kept in range": limited,
        "later layers held": held,
    }


@torch.no_grad()
def experiment(models: Sequence[str] = ("GPT-2", "SmolLM2")) -> dict:
    """Ask the recipe about the slot and about all pairs of objects, in two models."""
    return {name: one_model(name) for name in models}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        lines += [
            f"{name}, MLP {row['layer']}, {row['prompts']} prompts. Shift of the margin (logits):",
            (
                f"  {'the donor differs in':<18}{'whole prompt':>23}{'size':>7}{'mixed patch':>23}"
                f"{'kept in range':>23}"
            ),
        ]
        for title, found in {"slot": row["slot"], **row["pairs of objects"]}.items():
            limited = row["kept in range"].get(title)
            lines.append(
                f"  {title:<18}{w21b.shown(found['whole prompt']):>23}"
                f"{found['whole prompt, size']:>7.2f}{w21b.shown(found['mixed patch']):>23}"
                + (f"{w21b.shown(limited):>23}{limited['right to wrong']:>16}" if limited else "")
            )
        for title, found in row["later layers held"].items():
            lines.append(
                f"  {title}, MLP {row['layer']} swapped and later layers held: "
                f"{w21b.shown(found)}, size {found['size']:.2f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """All pairs of objects: the donor's whole prompt against the mixed patch."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 4.4), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        pairs = row["pairs of objects"]
        for y, found in enumerate(pairs.values()):
            for measure, color in (("whole prompt", core.BLUE), ("mixed patch", core.ORANGE)):
                axis.plot(found[measure]["interval"], [y, y], color=color, linewidth=2)
                label = None if y else measure
                axis.plot(found[measure]["mean"], y, "o", color=color, label=label)
        axis.axvline(0, color=core.INK, linewidth=1)
        axis.set_yticks(range(len(pairs)), list(pairs))
        axis.set_ylim(len(pairs) - 0.5, -0.5)
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_xlabel("Shift of the margin (logits)", color=core.MUTED, fontsize=10)
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
    figure.legend(
        *axes[0][0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=core.INK,
    )
    return core.titled(figure, "Every pair of objects")


if __name__ == "__main__":
    core.command("W23_models", experiment, summary, draw)
