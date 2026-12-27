"""W28 in three models: how lucky is each lens, and does the logit lens catch up?

This run takes many minutes, so it isn't in the notebook. It measures the luck of the J-lens as well,
offers every layer between the first and last of the nine depths, and compares the two lenses country by country.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, push, w27b, w28, w28b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
K = w28.K
J_LENS = "J-lens"
EXCHANGES = 1000
MATRICES = 10
SIGNS = 4000


def pushed(model: decoders.Decoder, states: Tensor, depths: Sequence[int]) -> Tensor:
    """What the J-lens makes of the states at each depth, before the unembedding."""
    return torch.stack(
        [w27b.Lens(model, layer).push(one) for layer, one in zip(depths, states, strict=True)]
    )


def frozen(model: decoders.Decoder, vectors: Tensor, capitals: Tensor, offered: int) -> dict:
    """All words compete. Choose a layer on one half of the countries, read the other half there.

    As in W28, the average that we subtract also comes from the half that chooses.
    """
    first, second = w28b.halves(vectors.shape[1])
    places = torch.empty(vectors.shape[1], dtype=torch.long)
    chosen = []
    for chooses, tested in ((first, second), (second, first)):
        relative = vectors[:offered] - vectors[:offered, chooses].mean(1, keepdim=True)
        ranks = torch.stack([push.places(model.lens(one), capitals) for one in relative])
        layer = int((ranks[:, chooses] < K).float().mean(1).argmax())
        chosen.append(layer)
        places[tested] = ranks[layer, tested]
    return {"places": places, "chosen": chosen}


def pairs(logit: Tensor, lens: Tensor) -> dict:
    """Compare two readers country by country, by the place of the capital.

    The null exchanges the two readers' names at random in each country.
    """
    gain = (logit + 1.0).log10() - (lens + 1.0).log10()
    generator = torch.Generator().manual_seed(0)
    signs = 2 * torch.randint(0, 2, (SIGNS, len(gain)), generator=generator) - 1
    as_large = (signs * gain).mean(1).abs() >= gain.mean().abs() - 1e-6
    return {
        "J-lens better": int((lens < logit).sum()),
        "logit lens better": int((lens > logit).sum()),
        "same place": int((lens == logit).sum()),
        "share of exchanges as large": as_large.float().mean().item(),
    }


def one_model(name: str) -> dict:
    model = decoders.load(name)
    countries = w27b.Countries(model)
    capitals = countries.capitals
    depths = [model.at_depth(share) for share in w28b.SHARES]
    every = list(range(depths[0], depths[-1] + 1))
    by_depth = countries.states(w28.SENTENCE)
    vectors = {
        w28b.LOGIT: by_depth[depths],
        J_LENS: pushed(model, by_depth[depths], depths),
    }

    def case(states: Tensor, k: int = K) -> dict:
        ranks = w28b.all_places(model, states, capitals)
        return w28b.one_case(w28b.luck, w28.recall, ranks, k, EXCHANGES)

    def matrices(states: Tensor) -> dict:
        """The scores of several random readers under the same rule."""
        own = torch.arange(len(capitals))
        scores = []
        for seed in range(MATRICES):
            ranks = w28b.all_places(model, w28b.random_reader(states, seed), capitals)
            scores.append(100 * w28.recall(ranks[:, own, own], K))
        return {
            "percent": sum(scores) / len(scores),
            "lowest and highest": [min(scores), max(scores)],
        }

    compared = {}
    for label, offered in (("all nine depths", 9), ("the first seven depths", 7)):
        found = {reader: frozen(model, one, capitals, offered) for reader, one in vectors.items()}
        compared[label] = {
            "blocks run": {
                reader: [depths[layer] for layer in one["chosen"]] for reader, one in found.items()
            },
            "percent": {
                reader: 100 * (one["places"] < K).float().mean().item()
                for reader, one in found.items()
            },
            "median place": {
                reader: int(one["places"].median()) + 1 for reader, one in found.items()
            },
            **pairs(found[w28b.LOGIT]["places"], found[J_LENS]["places"]),
        }
    return {
        "countries": len(capitals),
        "of": len(push.CAPITALS),
        "depths": depths,
        "nine depths": {reader: case(one) for reader, one in vectors.items()},
        "every layer": {w28b.LOGIT: case(by_depth[every])},
        "random matrices": {
            "nine depths": matrices(by_depth[depths]),
            "every layer": matrices(by_depth[every]),
        },
        "each lens at its chosen depth": compared,
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Measure the luck of both lenses, then compare them country by country."""
    return {name: one_model(name) for name in models}


# What we print and draw


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    percent = w28b.percent
    lines = [f"only the capitals compete, top {K}, best layer for each country"]
    for name, row in result.items():
        lines += [
            "",
            f"{name}, {row['countries']} of {row['of']} countries, nine depths: {row['depths']}",
        ]
        for offered in ("nine depths", "every layer"):
            label = (
                offered
                if offered == "nine depths"
                else f"blocks {row['depths'][0]}–{row['depths'][-1]}"
            )
            for reader, one in row[offered].items():
                lines.append(
                    f"  {label + ', ' + reader:<33}score {percent(one['score']):>4}   "
                    f"own luck {percent(one['luck, average']):>4}, "
                    f"95th percentile {percent(one['luck, 95th percentile']):>4}, "
                    f"like {one['like this many independent tries']:.1f} tries of {one['layers']}"
                )
            matrices = row["random matrices"][offered]
            low, high = matrices["lowest and highest"]
            formula = next(iter(row[offered].values()))["independent tries would give"]
            lines.append(
                f"  {label + ', random matrices':<33}score {percent(matrices['percent']):>4}   "
                f"({low:.0f} to {high:.0f}), formula {percent(formula)}"
            )
        lines.append("  all words compete, layer chosen on the other countries")
        for label, one in row["each lens at its chosen depth"].items():
            for reader in one["percent"]:
                lines.append(
                    f"    {label + ', ' + reader:<36}after {one['blocks run'][reader]} blocks, "
                    f"top {K}: {percent(one['percent'][reader]):>4}, "
                    f"median place {one['median place'][reader]:,}"
                )
            lines.append(
                f"    country by country: the J-lens is better in {one['J-lens better']}, "
                f"the logit lens in {one['logit lens better']}, same in {one['same place']}. "
                f"Exchanges as large: {one['share of exchanges as large']:.3f}"
            )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Each lens's own luck in each model, beside the luck of nine new tries."""
    figure, axis = plt.subplots(figsize=(8.4, 3.4), layout="constrained")
    looks = {w28b.LOGIT: (core.BLUE, -0.16), J_LENS: (core.ORANGE, 0.16)}
    for y, row in enumerate(result.values()):
        for reader, (color, offset) in looks.items():
            one = row["nine depths"][reader]
            low, high = one["luck, middle 95%"]
            axis.plot([low, high], [y + offset] * 2, color=color, linewidth=7, alpha=0.3)
            axis.scatter(one["luck, average"], y + offset, s=60, color=color, zorder=3)
            average = w28b.percent(one["luck, average"])
            axis.text(low - 1.5, y + offset, average, ha="right", va="center", color=core.INK)
            if y == 0:
                axis.text(high + 1.5, y + offset, reader, va="center", color=core.INK)
        formula = row["nine depths"][w28b.LOGIT]["independent tries would give"]
        axis.plot([formula] * 2, [y - 0.36, y + 0.36], color=core.INK, linewidth=2)
        if y == 0:
            axis.text(formula, y - 0.4, "nine new tries", ha="center", color=core.INK, fontsize=9)
    axis.set_yticks(range(len(result)), list(result))
    axis.set_ylim(len(result) - 0.5, -0.65)
    axis.set_xlim(0, 104)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("Score by luck, with the capitals exchanged (%)", color=core.MUTED)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(figure, "How lucky each lens is over the same nine depths")


if __name__ == "__main__":
    core.command("W28_models", experiment, summary, draw)
