"""W22, longer runs: how many circuits does a second model leave, and does W22b depend on the names?

This run takes minutes, so it isn't in the notebook. The first part prunes GPT-2 and SmolLM2 with
the same rule for the candidates. The second part repeats W22b with three new sets of prompts, with
five second wordings in GPT-2 and with one in SmolLM2.
"""

from __future__ import annotations

import functools
import operator
import random
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from statistics import fmean

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w21b, w22b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

MODELS = "GPT-2", "SmolLM2"
CANDIDATES = 17  # as many as in W22
SEEDS = 220, 221, 222
SECOND = "third", "saw", "call", "new", "work"

Head = tuple[int, int]
Circuit = tuple[Head, ...]


# Pruning in any of the models


class Sentence:
    """The share of the margin that a circuit keeps in one sentence. A candidate that is left out
    outputs its average over the calibration prompts, as in W22."""

    @torch.no_grad()
    def __init__(
        self,
        model: decoders.Decoder,
        items: Sequence[gpt2.Item],
        calibration: Sequence[gpt2.Item],
        sentence: str,
        candidates: Sequence[Head],
    ) -> None:
        self.model, self.candidates = model, candidates
        both = [*calibration, *map(gpt2.repeat_other_name, calibration)]
        average = w21b.Texts(model, [item.text(sentence) for item in both])
        self.means = [heads.mean(0) for heads in average.heads]
        self.texts = w21b.Texts(model, [item.text(sentence) for item in items])
        self.tokens = [
            torch.tensor([model.token(f" {getattr(item, name)}") for item in items])
            for name in ("answer", "repeated")
        ]
        self.second = torch.tensor([item.slot == 1 for item in items])
        self.first = min(layer for layer, _ in candidates)
        # The state after a layer depends only on the candidates kept up to that layer.
        self.states: dict[tuple[int, frozenset[Head]], Tensor] = {}

    @torch.no_grad()
    def margins(self, kept: Sequence[Head]) -> Tensor:
        resid = self.texts.before[self.first]
        for layer in range(self.first, self.model.layers):
            key = layer, frozenset(head for head in kept if head[0] <= layer)
            if key not in self.states:
                gone = [h for at, h in self.candidates if at == layer and (at, h) not in key[1]]

                def ablate(found: Tensor, layer: int = layer, gone: list[int] = gone) -> Tensor:
                    found = found.clone()
                    found[:, gone] = self.means[layer][gone]
                    return found

                self.states[key] = self.texts.step(layer, resid, ablate if gone else None)
            resid = self.states[key]
        logits, rows = self.model.lens(resid[:, 0]), torch.arange(len(resid))
        answer, repeated = (logits[rows, tokens] for tokens in self.tokens)
        return answer - repeated

    def share(self, kept: Sequence[Head], prompts: Tensor | slice = slice(None)) -> float:
        part, whole = (
            self.margins(heads)[prompts].mean().item() for heads in (kept, self.candidates)
        )
        return part / whole

    def score(self, kept: Sequence[Head]) -> float:
        return self.share(kept)

    def halves(self, kept: Sequence[Head]) -> list[float]:
        return [self.share(kept, half) for half in (~self.second, self.second)]


def largest_effects(model: decoders.Decoder) -> list[Head]:
    """The heads in the last half of the blocks whose removal changes the margin most."""
    layers = range(model.at_depth(1 / 2), model.layers)
    heads = [(layer, head) for layer in layers for head in range(model.heads)]
    items, calibration = gpt2.deal(32, 32, seed=5)
    paper = Sentence(model, items, calibration, gpt2.PAPER, heads)
    change = {gone: 1 - paper.score([head for head in heads if head != gone]) for gone in heads}
    return sorted(heads, key=lambda head: -abs(change[head]))[:CANDIDATES]


def circuits(model: decoders.Decoder, orders: int = 40, count: int = 48) -> dict:
    """Prune in many orders, as in W22, then test every circuit in both halves of three sentences."""
    candidates = largest_effects(model)
    fit, *test, calibration = gpt2.deal(*[count] * 4, seed=w22b.SEED)
    paper = Sentence(model, fit, calibration, gpt2.PAPER, candidates)
    rng = random.Random(0)
    schedule = [rng.sample(candidates, len(candidates)) for _ in range(orders)]
    kept = {gpt2.prune_until_stable(order, paper.score, w22b.BAR) for order in schedule}
    different = sorted(kept, key=lambda one: (len(one), one))
    overlap = [2 * len({*a} & {*b}) / (len(a) + len(b)) for a, b in combinations(different, 2)]
    tests = {
        name: Sentence(
            model,
            functools.reduce(operator.iadd, test, []),
            calibration,
            w22b.WORDINGS[name],
            candidates,
        )
        for name in ("paper", "new", "third")
    }
    alone = {f"{layer}.{head}": paper.score([(layer, head)]) for layer, head in candidates}
    best = max(alone, key=alone.__getitem__)
    return {
        "candidates": list(alone),
        "orders": orders,
        "circuits": [[f"{layer}.{head}" for layer, head in one] for one in different],
        "overlap": sum(overlap) / len(overlap) if overlap else 1.0,
        "tests": {
            name: {
                "kept": [test.score(one) for one in different],
                "halves": [test.halves(one) for one in different],
            }
            for name, test in tests.items()
        },
        "no candidate": paper.score([]),
        "best head alone": {"head": best, "kept": alone[best]},
    }


# W22b with other names, other second wordings and another model


def every_wording(seed: int, orders: int, count: int) -> dict:
    """W22b in GPT-2 for five second wordings, and what the first heads of the ranking keep."""
    pruning, *testing, calibration = gpt2.deal(*[count] * 4, seed=seed)
    on, tests = (
        {
            name: gpt2.Circuit(items, calibration, sentence)
            for name, sentence in w22b.WORDINGS.items()
        }
        for items in (pruning, functools.reduce(operator.iadd, testing, []))
    )
    rng = random.Random(0)
    heads = sorted(gpt2.CANDIDATES)
    schedule = [rng.sample(gpt2.CANDIDATES, len(heads)) for _ in range(orders)]
    w22b.warm_up([on["paper"]], schedule)
    for second in SECOND:
        w22b.warm_up([on["paper"], on[second]], schedule)
    paper = w22b.worse_half(on["paper"])
    without = {gone: paper(tuple(head for head in heads if head != gone)) for gone in heads}
    ranked = sorted(heads, key=without.__getitem__)
    return {
        "ranking": {
            "heads": [f"{layer}.{head}" for layer, head in ranked],
            "cost alone": [1 - without[head] for head in ranked],
            "kept by the first": [paper(tuple(ranked[: size + 1])) for size in range(len(ranked))],
        },
        "second wordings": {
            second: one_wording(schedule, on["paper"], on[second], tests, second)
            for second in SECOND
        },
    }


def in_another_model(
    model: decoders.Decoder, seed: int, orders: int, count: int, second: str = "third"
) -> dict:
    """W22b with the candidates of `circuits` and one second wording."""
    candidates = largest_effects(model)
    pruning, *testing, calibration = gpt2.deal(*[count] * 4, seed=seed)
    paper, other = (
        Sentence(model, pruning, calibration, w22b.WORDINGS[name], candidates)
        for name in ("paper", second)
    )
    tests = {
        name: Sentence(
            model, functools.reduce(operator.iadd, testing, []), calibration, sentence, candidates
        )
        for name, sentence in w22b.WORDINGS.items()
    }
    rng = random.Random(0)
    schedule = [rng.sample(candidates, len(candidates)) for _ in range(orders)]
    return {"second wordings": {second: one_wording(schedule, paper, other, tests, second)}}


def one_wording(
    schedule: list[list[Head]],
    paper: w22b.Sentence,
    other: w22b.Sentence,
    tests: Mapping[str, w22b.Sentence],
    second: str,
) -> dict:
    """The four recipes with one second wording, tested in the four that nobody pruned with."""
    recipes = w22b.compare_second_wording(
        schedule,
        gpt2.prune_until_stable,
        w22b.worse_half(paper),
        w22b.worse_half(other),
        random.Random(0).sample,
    )
    later = w22b.with_a_brake(recipes["both wordings"], schedule[0], w22b.worse_half(paper))
    tests = {name: test for name, test in tests.items() if name not in ("paper", second)}
    prompts = len(next(iter(tests.values())).margins(recipes["one wording"][0]))
    # Prompts that repeat the first name and prompts that repeat the second take turns.
    repeats_second = torch.arange(prompts) % 2 == 1
    judged = w22b.judge(recipes | later, tests, schedule[0], repeats_second, draws=1)
    return {
        "recipes": {
            name: {
                "size": row["size"],
                "different": row["different"],
                **{measure: row[measure]["mean"] for measure in w22b.MEASURES},
            }
            for name, row in judged.items()
        },
    }


@torch.no_grad()
def experiment(
    models: Sequence[str] = MODELS, seeds: Sequence[int] = SEEDS, orders: int = 16, count: int = 48
) -> dict:
    """Count the circuits in two models, and repeat W22b with other prompts, wordings and heads."""
    return {
        "circuits": {name: circuits(decoders.load(name)) for name in models},
        "orders": orders,
        "GPT-2": {str(seed): every_wording(seed, orders, count) for seed in seeds},
        "SmolLM2": {
            str(seed): in_another_model(decoders.load("SmolLM2"), seed, orders, count)
            for seed in seeds
        },
    }


# What we print and draw


def passing(shares: Iterable[float]) -> int:
    return sum(share >= w22b.BAR for share in shares)


def average(rows: Sequence[dict], recipe: str, measure: str) -> float:
    """The average over the sets of prompts."""
    return fmean(row["recipes"][recipe][measure] for row in rows)


def lines_for(found: dict[str, dict], second: str) -> list[str]:
    """One row for the average over the sets of prompts, and one row for each of them."""

    def cells(rows: Sequence[dict]) -> str:
        return "".join(
            f"{average(rows, name, 'size'):>8.1f}"
            + "".join(f"{100 * average(rows, name, measure):>6.0f}" for measure in w22b.MEASURES)
            for name in w22b.RECIPES
        )

    rows = {seed: every["second wordings"][second] for seed, every in found.items()}
    return [
        f"  {second:<8}{cells([*rows.values()])}",
        *(f"    {seed:<6}{cells([row])}" for seed, row in rows.items()),
    ]


def later_lines(found: dict[str, dict]) -> list[str]:
    """Three variants of the ranking, and their wins against both wordings."""
    rows = [row for every in found.values() for row in every["second wordings"].values()]
    lines = ["  Ranking variants. Brackets give wins, ties and losses against both wordings."]
    for name in w22b.LATER:
        cells = []
        for measure in w22b.MEASURES:
            wins = compared(found, measure, name, "both wordings")
            # A smaller distance is better.
            wins = wins[::-1] if measure == "distance" else wins
            cells.append(
                f"{100 * average(rows, name, measure):>5.0f} ({', '.join(map(str, wins))})"
            )
        # The two wins must come from the same prompts and the same second sentence.
        joint = sum(
            all(
                row["recipes"][name][key] > row["recipes"]["both wordings"][key]
                for key in w22b.MEASURES[:2]
            )
            for row in rows
        )
        lines.append(
            f"    {name:<27}{average(rows, name, 'size'):>5.1f}"
            + "".join(cells)
            + f"  Won both counts in {joint} of {len(rows)}"
        )
    return lines


def compared(found: dict[str, dict], measure: str, name: str, other: str) -> list[int]:
    """In how many single comparisons one recipe has more than another, as many, or less."""
    pairs = [
        (row["recipes"][name][measure], row["recipes"][other][measure])
        for every in found.values()
        for row in every["second wordings"].values()
    ]
    return [
        sum(a > b for a, b in pairs),
        sum(a == b for a, b in pairs),
        sum(a < b for a, b in pairs),
    ]


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result["circuits"].items():
        sizes = [len(one) for one in row["circuits"]]
        lines += [
            (
                f"{name}: {row['orders']} orders leave {len(sizes)} different circuits with "
                f"{min(sizes)} to {max(sizes)} heads, average F1 {row['overlap']:.2f}"
            ),
            f"  candidates: {', '.join(row['candidates'])}",
            *(
                f"  {test}: they keep {w22b.percent(min(found['kept']))} to "
                f"{w22b.percent(max(found['kept']))}, {passing(found['kept'])} of {len(sizes)} "
                f"pass, {passing(map(min, found['halves']))} pass in both halves"
                for test, found in row["tests"].items()
            ),
            (
                f"  head {row['best head alone']['head']} alone keeps "
                f"{w22b.percent(row['best head alone']['kept'])}, no candidate at all "
                f"{w22b.percent(row['no candidate'])}"
            ),
            "",
        ]
    head = f"  {'second':<8}" + "".join(f"{name:>26}" for name in w22b.RECIPES)
    for model, found, seconds in (
        ("GPT-2", result["GPT-2"], SECOND),
        ("SmolLM2", result["SmolLM2"], ("third",)),
    ):
        lines += [
            f"{model}, {len(found)} sets of prompts, {result['orders']} orders, four other wordings.",
            "For each recipe: heads, " + ", ".join(w22b.MEASURES),
            head,
            *(line for second in seconds for line in lines_for(found, second)),
            *(
                "  single removal against both wordings, {}: {} more, {} equal, {} less".format(
                    measure, *compared(found, measure, "single removal", "both wordings")
                )
                for measure in w22b.MEASURES
            ),
            *later_lines(found),
            "",
        ]
    lines += [
        "GPT-2, heads by the cost of removing each one alone, and what the first ones keep:",
    ]
    for seed, every in result["GPT-2"].items():
        columns = every["ranking"].values()
        lines.append(
            f"  {seed}: "
            + ", ".join(
                f"{head} ({100 * cost:+.0f}) {w22b.percent(kept)}"
                for head, cost, kept in zip(*columns, strict=True)
            )
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Both counts for each second wording, averaged over the sets of prompts."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4), sharey=True, layout="constrained")
    looks = [
        *zip(w22b.RECIPES, w22b.COLORS, ("o", "s", "^", "D"), w22b.RECIPES, strict=True),
        (w22b.ONE_MORE, core.INK, "P", "single removal, plus head 10.7"),
    ]
    for axis, measure in zip(axes, w22b.MEASURES, strict=False):
        for recipe, color, marker, label in looks:
            shares = [
                100
                * average(
                    [every["second wordings"][second] for every in result["GPT-2"].values()],
                    recipe,
                    measure,
                )
                for second in SECOND
            ]
            places = range(len(SECOND))
            axis.plot(
                shares,
                places,
                marker,
                color=color,
                markersize=8,
                label=label.capitalize(),
                clip_on=False,
            )
        axis.set_title(f"Keeps {measure} in both halves", loc="left", fontsize=11, color=core.INK)
        axis.set_xlim(0, 100)
        axis.set_xlabel("Checks (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
    axes[0].set_yticks(range(len(SECOND)), [f"Second wording: {one}" for one in SECOND])
    axes[0].set_ylim(len(SECOND) - 0.5, -0.5)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
        labelcolor=core.INK,
    )
    return core.titled(figure, "Which recipe finds circuits that also work elsewhere?")


if __name__ == "__main__":
    core.command("W22_models", experiment, summary, draw)
