"""W28: how much of a lens's score comes from the way we count?

We score three readers of GPT-2, one of them a random matrix, under strict and generous rules.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core
from . import push
from .w27 import push_forward

SENTENCE = "In {} the"
LAYERS = tuple(range(2, 11))  # blocks that have run before we read
FIXED_LAYER = 4  # the layer of W26 and W27
EARLY = 8  # the strict rule is repeated without the last two layers
K = 10
DRAWS = 20  # random matrices
READERS = ("random matrix", "logit lens", "J-lens")
SHARED = "one random matrix for all layers"
VOCABULARIES = ("all words", "only the capitals")
IN_ADVANCE, BEST = "layer chosen in advance", "best layer for each country"
STRICT = f"all words, {IN_ADVANCE}"


def recall(ranks: Tensor, k: int, chosen_layer: int | None = None) -> float:
    """Return the share of countries whose right word is among the `k` best at `chosen_layer`.
    Without a chosen layer, a country counts when at least one layer gets it right.

    `ranks` is `[layer, country]`, and the best word has rank 0.
    """
    hits = ranks < k
    counted = hits.any(0) if chosen_layer is None else hits[chosen_layer]
    return counted.float().mean().item()


@lru_cache(maxsize=1)
def readings() -> dict[str, Tensor]:
    """What each reader makes of each state, `[draw, layer, country, 768]`, before unembedding."""
    states = push.country_states(SENTENCE)[list(LAYERS)]
    pushed = []
    for layer, vectors in zip(LAYERS, states, strict=True):
        run, words = push.remaining_blocks(push.tokens_of(push.TEXTS), layer)
        pushed.append(push.push_all(push_forward, run, words, vectors))
    generator = torch.Generator().manual_seed(0)
    matrices = torch.randn(DRAWS, len(LAYERS), core.WIDTH, core.WIDTH, generator=generator)
    return {
        "random matrix": states @ matrices,
        SHARED: states @ matrices[:, :1],
        "logit lens": states[None],
        "J-lens": torch.stack(pushed)[None],
    }


@lru_cache(maxsize=1)
def halves() -> tuple[Tensor, Tensor]:
    """Split the countries into two random halves of the same size."""
    order = torch.randperm(len(push.CAPITALS), generator=torch.Generator().manual_seed(0))
    first, second = order.chunk(2)
    assert len(first) == len(second)
    return first, second


@lru_cache(maxsize=1)
def all_ranks() -> dict[tuple[str, str, int], Tensor]:
    """Ranks `[draw, layer, country]` of the capitals for each reader and vocabulary.

    The average state we subtract comes from one half of the countries, so there are two
    versions, one for each half.
    """
    capital = torch.tensor([core.token(f" {word}") for word in push.CAPITALS.values()])
    row = torch.arange(len(capital))
    _, model = core.load()
    unembed = model.lm_head.weight[capital]

    def capital_scores(resid: Tensor) -> Tensor:
        return model.transformer.ln_f(resid) @ unembed.T

    ranks = {}
    for reader, vectors in readings().items():
        for half, chosen_on in enumerate(halves()):
            relative = vectors - vectors[:, :, chosen_on].mean(2, keepdim=True)
            every, few = [], []
            for draw in relative:
                if reader == SHARED:  # only one rule needs it, so skip the other words
                    few.append(push.places(capital_scores(draw), row.expand(len(LAYERS), -1)))
                    continue
                scores = core.lens(draw)
                every.append(push.places(scores, capital.expand(len(LAYERS), -1)))
                few.append(push.places(scores[..., capital], row.expand(len(LAYERS), -1)))
            if every:
                ranks[reader, "all words", half] = torch.stack(every)
            ranks[reader, "only the capitals", half] = torch.stack(few)
    return ranks


def countries_interval(percent: float) -> list[float]:
    count = len(push.CAPITALS)
    low, high = core.wilson(round(percent * count / 100), count)
    return [100 * max(0.0, low), 100 * min(1.0, high)]


def score(
    recall: Callable,
    reader: str,
    vocabulary: str,
    best_layer: bool,
    k: int = K,
    last: int = LAYERS[-1],
) -> dict:
    """Choose a layer on one half of the countries, score the other half, then swap the halves.

    Only layers up to `last` can be chosen. With `best_layer`, nothing is chosen in advance, and
    each country may use its best layer.
    """
    offered = LAYERS.index(last) + 1
    first, second = halves()
    rates, chosen = [], []
    for half, (chosen_on, tested_on) in enumerate(((first, second), (second, first))):
        rows = []
        for ranks in all_ranks()[reader, vocabulary, half]:
            layer = None
            if not best_layer:
                layer = int((ranks[:offered, chosen_on] < k).float().mean(1).argmax())
                chosen.append(LAYERS[layer])
            rows.append(float(recall(ranks[:offered, tested_on], k, layer)))
        rates.append(rows)
    draws = 100 * torch.tensor(rates).mean(0)
    result = {"percent": draws.mean().item()}
    if len(draws) > 1:
        result["lowest and highest draw"] = [draws.min().item(), draws.max().item()]
    else:
        result["interval"] = countries_interval(result["percent"])
        if chosen:
            result["chosen layers"] = chosen
    return result


def other_capitals(recall: Callable, reader: str) -> dict:
    """The most generous rule, asked for the capitals of the *other* countries.

    This is how often a lens "finds" a capital that has nothing to do with the state.
    """
    count = len(push.CAPITALS)
    capital = torch.tensor([core.token(f" {word}") for word in push.CAPITALS.values()])
    _, model = core.load()
    unembed = model.lm_head.weight[capital]
    rates = []
    for chosen_on, tested_on in (halves(), halves()[::-1]):
        vectors = readings()[reader]
        relative = vectors - vectors[:, :, chosen_on].mean(2, keepdim=True)
        scores = model.transformer.ln_f(relative[:, :, tested_on]) @ unembed.T
        ranks = scores.argsort(-1, descending=True).argsort(-1)  # [draw, layer, tested, capital]
        others = torch.arange(count) != tested_on[:, None]
        rates += [float(recall(draw[:, others], K)) for draw in ranks]
    return {"percent": 100 * sum(rates) / len(rates)}


def by_layer(recall: Callable, reader: str) -> list[dict]:
    """The strict score at every single layer, with no choice at all."""
    rows = []
    for layer in range(len(LAYERS)):
        rates = [
            float(recall(all_ranks()[reader, "all words", half][0][:, tested_on], K, layer))
            for half, tested_on in enumerate(reversed(halves()))
        ]
        average = 100 * sum(rates) / len(rates)
        rows.append({"percent": average, "interval": countries_interval(average)})
    return rows


def paired_gap(recall: Callable, layers: dict[str, list[int]], last: int = LAYERS[-1]) -> dict:
    """J-lens minus logit lens on the same countries, each reader at its own layers."""
    offered = LAYERS[: LAYERS.index(last) + 1]
    hits, rates = {}, {}
    can_pair = True
    for reader, chosen in layers.items():
        by_country, by_half = [], []
        for half, tested_on in enumerate(reversed(halves())):
            ranks = all_ranks()[reader, "all words", half][0, : len(offered), tested_on]
            layer = offered.index(chosen[half])
            score = float(recall(ranks, K, layer))
            individual = [float(recall(column, K, layer)) for column in ranks.split(1, dim=1)]
            # The deliberately broken scorer reselects a layer on every call. Applied to
            # one country at a time it can give more hits than the score for the whole half.
            if abs(score - sum(individual) / len(individual)) > 1e-6:
                can_pair = False
            by_country.extend(individual)
            by_half.append(score)
        hits[reader] = torch.tensor(by_country)
        rates[reader] = sum(by_half) / len(by_half)
    if not can_pair:
        return {"points": 100 * (rates["J-lens"] - rates["logit lens"]), "interval": None}
    difference = 100 * (hits["J-lens"] - hits["logit lens"])
    return {"points": difference.mean().item(), "interval": core.interval(difference)}


def examples() -> dict:
    """The ten best capitals and the ten best words of the first random matrix."""
    tokenizer, _ = core.load()
    names, words = list(push.CAPITALS), list(push.CAPITALS.values())
    capital = torch.tensor([core.token(f" {word}") for word in words])
    vectors = readings()["random matrix"][0]
    relative = vectors - vectors[:, halves()[0]].mean(1, keepdim=True)
    ranks = all_ranks()["random matrix", "only the capitals", 0][0]
    rows = {}
    for country in [names[i] for i in halves()[1][:3].tolist()]:
        item = names.index(country)
        layer = int(ranks[:, item].argmin())
        scores = core.lens(relative[layer, item])
        rows[country] = {
            "best layer": LAYERS[layer],
            "all words": [tokenizer.decode([i]).strip() for i in scores.topk(4).indices.tolist()],
            "only the capitals": [words[i] for i in scores[capital].topk(K).indices.tolist()],
            "layers with the capital in the top 10": int((ranks[:, item] < K).sum()),
        }
    return rows


@torch.no_grad()
def experiment(recall: Callable[[Tensor, int, int | None], float] = recall) -> dict:
    """Score a random matrix, the logit lens and the J-lens under every rule."""
    count, tries = len(push.CAPITALS), len(LAYERS)
    result: dict = {
        "countries": count,
        "layers": list(LAYERS),
        "random matrices": DRAWS,
        "chance": {
            "one layer": 100 * K / count,
            "best of all layers": 100 * (1 - (1 - K / count) ** tries),
        },
    }
    result["scores"] = {
        f"top {k}": {
            f"{vocabulary}, {layer}": {
                reader: score(recall, reader, vocabulary, layer == BEST, k) for reader in READERS
            }
            for vocabulary in VOCABULARIES
            for layer in (IN_ADVANCE, BEST)
        }
        for k in (1, K)
    }
    result[SHARED] = score(recall, SHARED, "only the capitals", best_layer=True)
    result["by layer"] = {reader: by_layer(recall, reader) for reader in ("logit lens", "J-lens")}
    strict = result["scores"][f"top {K}"][STRICT]
    result["J-lens minus logit lens"] = {
        f"both at layer {FIXED_LAYER}": paired_gap(
            recall, dict.fromkeys(("logit lens", "J-lens"), [FIXED_LAYER] * 2)
        ),
        "each at the layer chosen in advance": paired_gap(
            recall, {reader: strict[reader]["chosen layers"] for reader in ("logit lens", "J-lens")}
        ),
    }
    early = {
        reader: score(recall, reader, "all words", best_layer=False, last=EARLY)
        for reader in ("logit lens", "J-lens")
    }
    result["early layers"] = {
        **early,
        "J-lens minus logit lens": paired_gap(
            recall, {reader: row["chosen layers"] for reader, row in early.items()}, last=EARLY
        ),
    }
    result["capitals of the other countries"] = {
        reader: other_capitals(recall, reader) for reader in READERS
    }
    result["examples"] = examples()
    return result


def percent(value: float) -> str:
    return f"{value:.0f}%"


def spread(row: dict) -> str:
    """Countries give the interval. For the random matrix we show the range over draws."""
    if draws := row.get("lowest and highest draw"):
        return f"({draws[0]:.0f} to {draws[1]:.0f})"
    low, high = row["interval"]
    return f"[{low:.0f}, {high:.0f}]"


def summary(result: dict) -> str:
    """Every score, then what the random matrix really said."""
    lines = [
        f"{result['countries']} countries, {SENTENCE.format('Hungary')!r}, layers {LAYERS[0]} to {LAYERS[-1]}",
        f"(a to b)  the lowest and highest of {result['random matrices']} random matrices",
        "[a, b]    a 95% interval over the countries, for one lens",
    ]
    for k, rules in result["scores"].items():
        title = f"capital in the {k}"
        lines += ["", f"{title:<46}" + "".join(f"{reader:>16}" for reader in READERS)]
        for rule, row in rules.items():
            cells = "".join(f"{percent(c['percent']):>5} {spread(c):>10}" for c in row.values())
            lines.append(f"  {rule:<46}{cells}")

    chance = result["chance"]
    shared = f"{percent(result[SHARED]['percent'])} {spread(result[SHARED])}"
    lines += [
        "",
        f"luck, one try: {K} of {result['countries']} capitals = {percent(chance['one layer'])}",
        f"luck, best of {len(LAYERS)} tries, if independent = {percent(chance['best of all layers'])}",
        f"luck, best of {len(LAYERS)} layers that share one random matrix = {shared}",
        "",
        f"{'all words, top 10, blocks run':<32}" + "".join(f"{layer:>5}" for layer in LAYERS),
    ]
    for reader, rows in result["by layer"].items():
        lines.append(f"  {reader:<30}" + "".join(f"{percent(row['percent']):>5}" for row in rows))

    def show_gap(row: dict) -> str:
        value = f"{row['points']:+.0f} points"
        if row["interval"] is None:
            return f"{value} (no paired interval, scoring countries separately changes the result)"
        low, high = row["interval"]
        return f"{value} [{low:+.0f}, {high:+.0f}]"

    lines += ["", "J-lens minus logit lens, all words, top 10"]
    for name, row in result["J-lens minus logit lens"].items():
        lines.append(f"  {name:<38}{show_gap(row)}")

    early = result["early layers"]
    gap = early["J-lens minus logit lens"]
    rates = ", ".join(f"{n} {percent(early[n]['percent'])}" for n in ("logit lens", "J-lens"))
    label = f"only layers {LAYERS[0]} to {EARLY} on offer"
    lines.append(f"  {label:<38}{show_gap(gap)}  ({rates})")
    others = ", ".join(
        f"{reader} {percent(row['percent'])}"
        for reader, row in result["capitals of the other countries"].items()
    )
    lines += [
        "",
        f"some other country's capital, {VOCABULARIES[1]}, top {K}, {BEST}",
        f"  {others}",
    ]

    lines += ["", "the first random matrix, at the layer where it looks best"]
    for country, row in result["examples"].items():
        lines += [
            f"  {country}, after {row['best layer']} blocks",
            f"    best words     {', '.join(row['all words'])}",
            f"    best capitals  {', '.join(row['only the capitals'])}",
        ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Three rules for all three readers, then the strict rule at every layer."""
    figure, (axis, layers) = plt.subplots(
        1, 2, figsize=(9.6, 4.4), width_ratios=(1.35, 1), layout="constrained"
    )
    rules = {
        f"all words, {IN_ADVANCE}": "All words,\nlayer chosen\nin advance",
        f"only the capitals, {IN_ADVANCE}": "Only capitals,\nlayer chosen\nin advance",
        f"only the capitals, {BEST}": "Only capitals,\nbest layer for\neach country",
    }
    luck = {
        1: (result["chance"]["one layer"], "luck"),
        2: (result["chance"]["best of all layers"], "luck, nine independent tries"),
    }
    colors = dict(zip(READERS, (core.MUTED, core.BLUE, core.ORANGE), strict=True))
    for y, rule in enumerate(rules):
        for offset, (reader, row) in enumerate(result["scores"][f"top {K}"][rule].items()):
            at, value = y + 0.27 * (offset - 1), row["percent"]
            draws = row.get("lowest and highest draw")
            low, high = draws or row["interval"]
            axis.barh(at, value, height=0.24, color=colors[reader])
            if draws:  # a range over matrices, so it looks different from an interval
                axis.plot(draws, [at, at], color=core.INK, linewidth=1, linestyle=":", marker="|")
            else:
                axis.plot([low, high], [at, at], color=core.INK, linewidth=1.3)
            label = percent(value) + ("" if y else f"  {reader}")
            axis.text(max(value, high) + 2, at, label, va="center", color=core.INK)
            if y in luck and reader == READERS[0]:
                where, name = luck[y]
                axis.plot([where] * 2, [at - 0.17, at + 0.12], color=core.INK, linewidth=2)
                axis.text(where, at - 0.19, name, ha="center", fontsize=9, color=core.MUTED)
    axis.set_yticks(range(len(rules)), list(rules.values()))
    axis.set_ylim(len(rules) - 0.5, -0.6)
    axis.set_xlim(0, 135)
    axis.set_xticks(range(0, 101, 25))
    note = "Solid: 95% interval over countries. Dotted: lowest to highest of the random matrices."
    axis.set_xlabel(f"Capital among the ten best (%)\n{note}", color=core.MUTED, fontsize=9)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)

    for reader, rows in result["by layer"].items():
        rates = [row["percent"] for row in rows]
        layers.plot(result["layers"], rates, color=colors[reader], marker="o", linewidth=2)
        height = rates[4] + (8 if reader == "J-lens" else -10)
        layers.text(6, height, reader, color=colors[reader], fontweight="bold", ha="center")
    layers.set_ylim(-12, 104)
    layers.set_yticks(range(0, 101, 25))
    layers.set_xticks(result["layers"])
    layers.set_xlabel("Blocks run before reading", color=core.MUTED)
    layers.set_title(
        "All words, one layer at a time (%)", loc="left", fontsize=10.5, color=core.INK
    )
    core.style(layers, grid="y")
    return core.titled(figure, "How often each reader finds the capital, under three rules")


def check(function: Callable[..., float]) -> None:
    #                     country  0   1   2   3   4   5   6
    ranks = torch.tensor(
        [
            [5, 0, 30, 12, 9, 25, 40],
            [0, 4, 22, 1, 2, 16, 33],
            [14, 11, 0, 8, 7, 3, 21],
            [28, 2, 10, 19, 6, 0, 15],
            [17, 20, 13, 31, 24, 18, 2],
        ]
    )
    kept = ranks.clone()
    cases = [(k, layer) for k in (1, 3, 10, 11) for layer in (*range(len(ranks)), None)]
    answers = []
    for case in cases:
        value = function(ranks, *case)
        assert torch.equal(ranks, kept), "Your function changed `ranks` itself."
        assert torch.as_tensor(value).numel() == 1, "Return one number, not one per country."
        answers.append(float(value))
    assert float(function(ranks, 3)) == answers[cases.index((3, None))], (
        "`chosen_layer` should be None when it isn't given."
    )

    def close(other: Callable[[Tensor, int, int | None], Tensor]) -> bool:
        """Does this rule give the same answers in every case?"""
        wanted = [float(other(ranks < k, k, layer)) for k, layer in cases]
        return torch.allclose(torch.tensor(answers), torch.tensor(wanted), atol=1e-4)

    def right(hits: Tensor, k: int, layer: int | None) -> Tensor:
        return (hits.any(0) if layer is None else hits[layer]).float().mean()

    def best_single(hits: Tensor) -> Tensor:
        return hits.float().mean(1).max()

    mistakes = {
        "Return a share between 0 and 1, not a count.": lambda h, k, n: 7 * right(h, k, n),
        "Row 0 is a real choice. Test `chosen_layer is None`.": lambda h, k, n: right(
            h, k, n or None
        ),
        "Rank 0 is the best, so the 3 best words have ranks 0, 1 and 2.": lambda h, k, n: right(
            ranks <= k, k, n
        ),
        "Use the `k` you are given. It isn't always 3.": lambda h, k, n: right(ranks < 3, 3, n),
        "Use the `k` you are given. It isn't always 10.": lambda h, k, n: right(ranks < 10, 10, n),
        "`k` counts words, not layers. Look at every layer.": lambda h, k, n: right(
            h[:k] if n is None else h, k, n
        ),
        "With a chosen layer, read that row, even if another layer does better on these "
        "countries.": lambda h, k, n: h.any(0).float().mean() if n is None else best_single(h),
        "Without a chosen layer, let each country use its own best layer.": lambda h, k, n: (
            best_single(h) if n is None else right(h, k, n)
        ),
        "Count each country once, not once per layer.": lambda h, k, n: (
            h.float().mean() if n is None else right(h, k, n)
        ),
        "Without a chosen layer, one good layer is enough. It needn't be all of them.": (
            lambda h, k, n: right(h.all(0)[None], k, 0) if n is None else right(h, k, n)
        ),
    }
    for message, mistake in mistakes.items():
        assert not close(mistake), message
    for (k, layer), value in zip(cases, answers, strict=True):
        wanted = float(right(ranks < k, k, layer))
        assert abs(value - wanted) < 1e-4, (
            f"With k={k} and chosen_layer={layer} the share is {wanted:.3f}, not {value:.3f}."
        )


BROKEN = """
def broken_recall(ranks, k, chosen_layer=None):
    hits = ranks < k
    if chosen_layer is None:
        return hits.any(0).float().mean().item()
    return hits.float().mean(1).max().item()
"""
BROKEN_RUN = "w28.experiment(recall=broken_recall)"


if __name__ == "__main__":
    core.command("W28", experiment, summary, draw)
