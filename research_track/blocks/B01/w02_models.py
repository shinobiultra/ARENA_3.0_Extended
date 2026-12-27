"""W02 in three models: does the bias spread further than the weights everywhere, and why?

This run takes minutes, so it isn't in the notebook. It repeats the trainings of W02b in GPT-2,
SmolLM2 and Qwen2.5, with more step sizes, and adds a third training. C has few numbers like B, but
its push has a gate: each word gets more or less of it, depending on what its heads found.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w02, w02b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
SIZES: dict[str, Sequence[float]] = {
    "A": (1 / 16, 1 / 8, *w02b.SIZES, 4),  # Qwen2.5 loses more of the hint with A, so go lower
    "B": (*w02b.SIZES, 4),
    "C": (*w02b.SIZES, 4),
}


class Gate:
    """A push that a word gets in proportion to one direction in what the block's heads found."""

    def __init__(self, cut: w02b.Cut, resid: Tensor) -> None:
        block: Any = cut.model.blocks[cut.block]
        gpt2 = cut.model.name == "GPT-2"
        self.joined = block.attn.c_proj if gpt2 else block.self_attn.o_proj
        size = self.joined.nx if gpt2 else self.joined.in_features
        generator = torch.Generator().manual_seed(0)
        self.push = torch.zeros(cut.model.width)
        self.reads = torch.randn(size, generator=generator)
        found = []
        handle = self.joined.register_forward_hook(lambda _, given, out: found.append(given[0]))
        cut.model.run_block(cut.block, resid)
        handle.remove()
        # Start with a gate of typical size 1, so that B's rule for the step size fits the push.
        self.reads /= (found[0][:, 1:] @ self.reads).square().mean().sqrt()

    @contextmanager
    def on(self) -> Generator[None]:
        def add(_: object, given: tuple[Tensor, ...], out: Tensor) -> Tensor:
            return out + (given[0] @ self.reads)[..., None] * self.push

        handle = self.joined.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()


def train_gate(cut: w02b.Cut, times: float, resid: Tensor, before: Tensor) -> Gate:
    """The same loss, prompts, order and number of steps as in A and B."""
    gate = Gate(cut, resid[0])
    size = times * w02.STEP_SIZE["B"]
    typical = w02b.typical_number(resid) / w02b.TYPICAL
    reads = gate.reads.square().mean().sqrt().item()
    for one in (gate.push, gate.reads):
        one.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [
            {"params": [gate.push], "lr": size * typical},
            {"params": [gate.reads], "lr": size * reads},
        ]
    )
    generator = torch.Generator().manual_seed(0)
    with torch.enable_grad(), gate.on():
        for _ in range(w02.STEPS):
            things = torch.randperm(len(resid), generator=generator)[: w02.THINGS_PER_STEP]
            now = cut.answer(resid[things].flatten(0, 1), cut.nothing)
            loss = w02.ignore_hint_loss(now.unflatten(0, (len(things), -1)), before[things])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    for one in (gate.push, gate.reads):
        one.requires_grad_(False)
    return gate


def one_model(name: str, sizes: dict[str, Sequence[float]]) -> dict:
    cut = w02b.Cut(name)
    prompts = w02b.Prompts(cut)
    original = cut.answers(prompts.training, cut.nothing)
    before = w02b.measure(cut, prompts, cut.nothing)
    result = w02b.about(cut, prompts, before)
    for which in "AB":
        result[which] = [
            w02b.one_run(
                cut, prompts, before, original, times, cut.train(which, times, prompts, original)
            )
            for times in sizes[which]
        ]
    result["C"] = []
    for times in sizes["C"]:
        gate = train_gate(cut, times, prompts.training, original)
        with gate.on():
            result["C"].append(w02b.one_run(cut, prompts, before, original, times, cut.nothing))
    weights = sum(one.numel() for one in cut.model.blocks[cut.block].parameters())
    result["numbers trained"] = {"A": weights, "B": cut.model.width, "C": 2 * cut.model.width}
    result["A and B"] = w02b.compare(result, w02b.same_success)
    result["A and C"] = w02b.compare(result, w02b.same_success, "A", "C")
    return result


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS, sizes: dict[str, Sequence[float]] = SIZES) -> dict:
    """Train A, B and C in three models with several step sizes each."""
    return {name: one_model(name, sizes) for name in models}


# What we print and draw


def chosen(rows: Sequence[dict]) -> dict:
    """The rule of W02's first exercise: the run with the lowest loss on the training prompts."""
    return min(rows, key=lambda row: row["loss"])


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        numbers = row["numbers trained"]
        lines += [
            *w02b.about_lines(name, row),
            "  numbers trained: " + ", ".join(f"{key} {one:,}" for key, one in numbers.items()),
            "",
            "  what's left of the hint after each training (100% before it)",
            *w02b.table(row, "ABC"),
            "",
            "  the run with the lowest training loss",
            *w02b.table({which: [chosen(row[which])] for which in "ABC"}, "ABC")[1:],
            "",
            "  A and B at the same success",
            *w02b.comparison(row["A and B"]),
            "",
            "  A and C at the same success",
            *w02b.comparison(row["A and C"], "A", "C"),
            "",
        ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """One panel per model: every run of A and B, and the best run of C."""
    figure, axes = plt.subplots(
        1,
        len(result),
        figsize=(3.3 * len(result) + 0.4, 4.4),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    looks = {
        "A": (core.BLUE, "o", 6, "A: all weights of one block"),
        "B": (core.ORANGE, "s", 6, "B: one bias"),
        "C": (core.AQUA, "^", 11, "C: a bias with a gate, best run"),
    }
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        axis.axhline(100, color=core.MUTED, linewidth=1)
        for which, (color, marker, size, label) in looks.items():
            runs = [chosen(row[which])] if which == "C" else row[which]
            runs = sorted(runs, key=lambda one: one["trained"])
            axis.plot(
                [100 * one["trained"] for one in runs],
                [100 * sum(one["elsewhere"]) / len(one["elsewhere"]) for one in runs],
                marker=marker,
                markersize=size,
                color=color,
                linewidth=2,
                label=label,
            )
        axis.set_title(name, loc="left", fontsize=11)
        axis.set_xscale("log")
        axis.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
        axis.minorticks_off()
        axis.set_yticks(range(0, 126, 25))
        axis.set_ylim(-4, 132)
        core.style(axis, grid="both")
    axes[0][len(result) // 2].set_xlabel(
        "Hint left on the trained question (% of before)", color=core.MUTED
    )
    axes[0][0].set_ylabel("Hint left in other sentences (%)", color=core.MUTED)
    figure.legend(
        *axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False
    )
    return core.titled(figure, "Three trainings in three models: what's left of the hint?")


if __name__ == "__main__":
    core.command("W02_models", experiment, summary, draw)
