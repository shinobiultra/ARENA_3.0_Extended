"""W30 in three models: which endings beat the threshold, and what does varied training change?

This run trains a dozen readers. It takes many minutes, so it isn't in the notebook. It uses a GPU if
there is one. GPT-2 appears with a second seed only, since W30 and W30b have the first.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from . import gpt2_core as core
from . import vector_reader as vr
from . import w30, w30b
from .w29 import percent
from .w29_models import SEEDS, reading

FRONT = " by accident", " in the rain"


def say(reader: vr.Reader, texts: list[str], truth: list[str]) -> w30.Panel:
    prompts = vr.Prompts([vr.QUESTIONS["place"]])
    said, confidence = reader.answer(prompts, vr.collect(texts))
    return w30.Panel(texts, truth, said[0], confidence[0].cpu())


def unknowns(panel: w30.Panel) -> dict:
    """How often the reader says *unknown* when no place is named."""
    return w30.share(~panel.answered[~panel.named])


def wrong_above(panel: w30.Panel, threshold: float) -> dict:
    given = panel.answered & (panel.confidence >= threshold)
    return {"wrong": int((given & ~panel.correct).sum()), "of": int(given.sum())}


def one_reader(name: str, seed: int) -> dict:
    """W30's promise, W30b's comparison and the test of the state, for one model and one seed."""
    with reading(name):
        readers = {
            w30b.PLAIN: vr.train(w30.training_rows(), w30.STEPS, seed),
            w30b.VARIED: vr.train(w30.training_rows(w30.VARIED), w30.STEPS, seed),
        }
        found: dict = {"readers": {}, "endings": {}}
        tested = {ending: w30b.panels(readers, ending) for ending in w30b.ENDINGS}
        for label, reader in readers.items():
            chosen_on = [
                say(reader, *w30.sentences(ending, "choose", w30.CHOSEN_ON))
                for ending in w30.CALIBRATED
            ]
            front = {
                ending: say(reader, *w30.sentences(ending, "test", front=True)) for ending in FRONT
            }
            with torch.device("cpu"):
                seen = w30.pool(chosen_on)
                threshold = w30.choose_threshold(
                    seen.confidence, seen.correct, seen.answered, w30.RISK
                )
                mine = {ending: panels[label] for ending, panels in tested.items()}
                four = w30.pool([mine[ending] for ending in w30.CALIBRATED])
                found["readers"][label] = {
                    "threshold": threshold,
                    "those four together": wrong_above(four, threshold),
                    "endings": {
                        ending.strip() or "no ending": {
                            "unknown, no place named": unknowns(panel),
                            "above the threshold": wrong_above(panel, threshold),
                        }
                        for ending, panel in mine.items()
                    },
                    "in front": {
                        ending.strip(): unknowns(panel) for ending, panel in front.items()
                    },
                }
        for ending, panels in tested.items():
            found["endings"][ending.strip() or "no ending"] = w30b.compare(
                w30b.wrong_in_top, panels
            )
        found["is it in the state"] = w30.place_in_state(readers[w30b.PLAIN])
        return found


def experiment(models: Sequence[str] = tuple(SEEDS)) -> dict:
    """Train both readers of W30b on each model, and repeat the main counts of W30 and W30b."""
    return {
        name: {"seeds": {str(seed): one_reader(name, seed) for seed in SEEDS[name]}}
        for name in models
    }


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        for seed, found in row["seeds"].items():
            lines += [f"{name}, seed {seed}", f"  {'':<20}{w30b.PLAIN:^36}{w30b.VARIED:^36}"]
            lines.append(f"  {'':<20}" + f"{'says unknown':>16}{'wrong above threshold':>24}" * 2)
            readers = found["readers"].values()
            for ending in next(iter(readers))["endings"]:
                text = f"  {ending:<20}"
                for reader in readers:
                    one = reader["endings"][ending]
                    wrong = one["above the threshold"]
                    text += f"{percent(one['unknown, no place named']['rate']):>16}"
                    text += f"{f'{wrong["wrong"]} of {wrong["of"]}':>24}"
                lines.append(text)
            for ending in FRONT:
                text = f"  {ending.strip() + ', in front':<20}"
                for reader in readers:
                    text += f"{percent(reader['in front'][ending.strip()]['rate']):>16}{'':>24}"
                lines.append(text)
            text = f"  {'first four together':<20}"
            for reader in readers:
                wrong = reader["those four together"]
                text += f"{f'threshold {reader["threshold"]:.3f}':>16}"
                text += f"{f'{wrong["wrong"]} of {wrong["of"]}':>24}"
            lines += [text, *w30b.table(found["endings"], w30b.COUNTS)]
            lines.append("  no place named, against a sentence with one: pairs in the right order")
            for ending, kinds in found["is it in the state"]["endings"].items():
                cells = [
                    f"{opponent}, {scorer}: {percent(one['right order'])}"
                    for opponent, scorers in kinds.items()
                    for scorer, one in scorers.items()
                ]
                lines.append(f"    {ending:<18}" + "; ".join(cells))
            lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """How often each reader says *unknown* after each ending when no place is named."""
    runs = [
        (f"{name}, seed {seed}", found)
        for name, row in result.items()
        for seed, found in row["seeds"].items()
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=(9.4, 0.5 * len(runs) + 2.2), sharey=True, layout="constrained"
    )
    for axis, label in zip(axes, (w30b.PLAIN, w30b.VARIED), strict=True):
        rows = [
            [
                100 * one["unknown, no place named"]["rate"]
                for one in found["readers"][label]["endings"].values()
            ]
            for _, found in runs
        ]
        endings = list(runs[0][1]["readers"][label]["endings"])
        axis.imshow(rows, cmap="Blues", vmin=0, vmax=130, aspect="auto")
        for y, row in enumerate(rows):
            for x, value in enumerate(row):
                ink = "white" if value > 75 else core.INK
                axis.text(x, y, f"{value:.0f}", ha="center", va="center", fontsize=9, color=ink)
        axis.set_xticks(range(len(endings)), endings, rotation=40, ha="right")
        axis.set_yticks(range(len(runs)), [run for run, _ in runs])
        axis.set_title(label, loc="left", fontsize=11, color=core.INK)
        axis.tick_params(length=0, colors=core.INK)
        axis.spines[:].set_visible(False)
    return core.titled(figure, 'No place is named. How often does the reader say "unknown"? (%)')


if __name__ == "__main__":
    core.command("W30_models", experiment, summary, draw)
