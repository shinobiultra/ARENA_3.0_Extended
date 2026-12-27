"""W28, second exercise: how lucky is this lens?

A random matrix gets a new try at every layer. A real lens doesn't, because its layers resemble one
another. We measure a reader's own luck: exchange the countries, keep the layers together, and put
the result through the same rule.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache, partial

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, push, w28
from . import gpt2_core as core
from .w27b import Countries

MODELS = "GPT-2", "SmolLM2"  # Qwen2.5 and the J-lens need more time, see w28_models
SHARES = tuple(layer / core.LAYERS for layer in w28.LAYERS)  # the nine depths of W28
HALF = 5  # how many of the nine depths lie in the first half of a model
K, DRAWS, SPLITS = w28.K, 1000, 100
ABOVE = f"splits of {SPLITS} with a score above 95% of its luck"
RANDOM, LOGIT = "random matrix", "logit lens"

Luck = Callable[..., tuple[float, Tensor, float]]


def luck(ranks: Tensor, rule: Callable[[Tensor], float], draws: int) -> tuple[float, Tensor, float]:
    """Score a reader, and find out what the same reader would score by luck. `ranks[l, i, j]` is
    the place of country `j`'s capital when the reader reads country `i`'s state at layer `l`.
    `rule` takes places of shape `[layer, country]` and returns one score. Score the right capitals
    first. Then, `draws` times, deal out the capitals at random, each one once, and score again. The
    lucky reader must get exactly as many real tries as yours. Return the reader's score, the
    `draws` lucky scores as one tensor, and the share of lucky scores that are at least as high as
    the reader's.
    """
    state = torch.arange(ranks.shape[1])
    score = rule(ranks[:, state, state])
    lucky = torch.tensor([rule(ranks[:, state, torch.randperm(len(state))]) for _ in range(draws)])
    return score, lucky, (lucky >= score).float().mean().item()


# Places of all capitals in all states


def halves(count: int, seed: int = 0) -> tuple[Tensor, Tensor]:
    """Two random halves of the countries. Seed 0 gives the halves of W28 for GPT-2."""
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    first, second = order.chunk(2)
    return first, second


def all_places(model: decoders.Decoder, vectors: Tensor, capitals: Tensor, seed: int = 0) -> Tensor:
    """The place of every capital among the capitals, `[layer, country, capital]`.

    `vectors` is `[layer, country, width]`. As in W28, the average that we subtract from a state
    comes from the half of the countries that it isn't in.
    """
    first, second = halves(vectors.shape[1], seed)
    relative = torch.empty_like(vectors)
    for here, there in ((first, second), (second, first)):
        relative[:, here] = vectors[:, here] - vectors[:, there].mean(1, keepdim=True)
    # The logit lens, but only for the capitals. Nobody else competes, and it's 1,000 times less work.
    _, _, normalize, unembed = model._parts
    scores = normalize(relative) @ unembed.weight[capitals].T
    return (scores[..., None, :] > scores[..., :, None]).sum(-1)


@lru_cache(maxsize=4)
def exchanges(count: int) -> Tensor:
    """The same random orders every time, `[draw, country]`."""
    generator = torch.Generator().manual_seed(0)
    return torch.stack([torch.randperm(count, generator=generator) for _ in range(DRAWS)])


def beats_its_luck(ranks: Tensor, k: int) -> bool:
    """Is the score above 95% of the reader's own lucky scores? The same exchanges every time."""
    own, orders = torch.arange(ranks.shape[1]), exchanges(ranks.shape[1])
    lucky = (ranks[:, own, orders] < k).any(0).double().mean(-1)
    score = (ranks[:, own, own] < k).any(0).double().mean()
    return bool(score > lucky.quantile(0.95) + 1e-9)


def random_reader(states: Tensor, seed: int = 0) -> Tensor:
    """What one random matrix per layer makes of the states."""
    layers, _, width = states.shape
    generator = torch.Generator().manual_seed(seed)
    return states @ torch.randn(layers, width, width, generator=generator)


# The experiment


def independent_tries(layers: int, k: int, count: int) -> float:
    """What a reader scores by luck if each layer is a new try."""
    return 100 * (1 - (1 - k / count) ** layers)


def like_tries(percent: float, k: int, count: int) -> float:
    """How many independent tries would give this average luck."""
    return math.log(1 - min(percent, 99.999) / 100) / math.log(1 - k / count)


def one_case(luck: Luck, recall: Callable, ranks: Tensor, k: int, draws: int) -> dict:
    """One reader under one rule: each country may use its best layer."""
    torch.manual_seed(0)
    score, lucky, share = luck(ranks, partial(recall, k=k), draws)
    lucky = 100 * torch.as_tensor(lucky, dtype=torch.float64)
    layers, count, _ = ranks.shape
    average = lucky.mean().item()
    return {
        "layers": layers,
        "top": k,
        "score": 100 * float(score),
        "luck, average": average,
        "luck, 95th percentile": lucky.quantile(0.95).item(),
        "luck, middle 95%": lucky.quantile(torch.tensor([0.025, 0.975]).double()).tolist(),
        "share of lucky scores as high": float(share),
        "independent tries would give": independent_tries(layers, k, count),
        "like this many independent tries": like_tries(average, k, count),
    }


def logit_case(first: int, k: int) -> str:
    return f"{LOGIT}, first {first} depths, top {k}"


def other_splits(model: decoders.Decoder, states: Tensor, capitals: Tensor) -> dict:
    """Split the countries in other ways. How often does the logit lens beat its own luck?"""
    wins = {K: 0, 1: 0}
    for seed in range(SPLITS):
        ranks = all_places(model, states, capitals, seed)
        for k in wins:
            wins[k] += beats_its_luck(ranks, k)
    return {logit_case(len(states), k): count for k, count in wins.items()}


@torch.no_grad()
def experiment(
    luck: Luck = luck,
    recall: Callable = w28.recall,
    models: Sequence[str] = MODELS,
    draws: int = DRAWS,
    first: int = HALF,
    other_halves: bool = True,
) -> dict:
    """Measure each reader's own luck when every country may use its best layer.

    The stricter cases use only the `first` of the nine depths. With `other_halves`, we also split
    the countries in other ways. That part always uses our own exchanges.
    """
    result = {"exchanges": draws, "models": {}}
    for name in models:
        model = decoders.load(name)
        countries = Countries(model)
        depths = [model.at_depth(share) for share in SHARES]
        states = countries.states(w28.SENTENCE)[depths]
        places = {
            RANDOM: all_places(model, random_reader(states), countries.capitals),
            LOGIT: all_places(model, states, countries.capitals),
        }
        cases = {f"{reader}, nine depths, top {K}": (one, K) for reader, one in places.items()}
        for k in (K, 1):
            cases[logit_case(first, k)] = places[LOGIT][:first], k
        result["models"][name] = {
            "countries": len(countries.capitals),
            "of": len(push.CAPITALS),
            "blocks run": depths,
            "cases": {
                case: one_case(luck, recall, ranks, k, draws) for case, (ranks, k) in cases.items()
            },
            ABOVE: other_splits(model, states[:first], countries.capitals) if other_halves else {},
        }
    return result


# What we print and draw


def percent(value: float) -> str:
    return f"{value:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    draws = result["exchanges"]
    lines = [f"Only the capitals compete, best layer for each country, {draws:,} exchanges"]
    for name, row in result["models"].items():
        lines += [
            "",
            f"{name}, {row['countries']} of {row['of']} countries, blocks run: {row['blocks run']}",
            (
                f"  {'':<36}{'score':>7}{'own luck':>10}{'95% below':>11}{'as high':>9}"
                f"{'new tries':>11}{'like':>12}"
            ),
        ]
        for case, one in row["cases"].items():
            as_high = round(one["share of lucky scores as high"] * draws)
            lines.append(
                f"  {case:<36}{percent(one['score']):>7}{percent(one['luck, average']):>10}"
                f"{percent(one['luck, 95th percentile']):>11}{as_high:>9,}"
                f"{percent(one['independent tries would give']):>11}"
                f"{one['like this many independent tries']:>6.1f} tries"
            )
        lines += [
            f"  {case}: above 95% of its luck in {count} of {SPLITS} splits into halves"
            for case, count in row[ABOVE].items()
        ]
    lines += [
        "",
        "own luck: the average score after an exchange. 95% below: 95% of these scores are below it",
        "as high: how many exchanges score at least as much as the reader",
        "new tries: the luck of a reader whose layers are independent, each one a new try",
        "like: how many such tries would have this reader's luck",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Each reader's score beside its own luck, and beside the luck of independent layers."""
    models = result["models"]
    figure, axes = plt.subplots(
        1, len(models), figsize=(9.6, 3.7), sharey=True, layout="constrained", squeeze=False
    )
    for axis, (name, row) in zip(axes[0], models.items(), strict=True):
        for y, one in enumerate(row["cases"].values()):
            low, high = one["luck, middle 95%"]
            axis.barh(y, high - low, left=low, height=0.42, color=core.GRID)
            axis.plot([one["luck, average"]] * 2, [y - 0.21, y + 0.21], color=core.MUTED)
            axis.scatter(
                one["independent tries would give"], y, marker="|", s=190, color=core.INK, zorder=3
            )
            axis.scatter(one["score"], y, s=70, color=core.ORANGE, zorder=4)
        axis.set_title(
            f"{name}, {row['countries']} countries", loc="left", fontsize=10.5, color=core.INK
        )
        axis.set_xlim(-4, 106)
        axis.set_xticks(range(0, 101, 25))
        axis.set_xlabel("Countries with the capital in the list (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    cases = next(iter(models.values()))["cases"]
    labels = [case[0].upper() + case[1:].replace(", ", ",\n", 1) for case in cases]
    axes[0, 0].set_yticks(range(len(labels)), labels)
    axes[0, 0].set_ylim(len(labels) - 0.5, -0.5)
    handles = [
        plt.Line2D([], [], color=core.ORANGE, marker="o", linestyle="", markersize=8),
        plt.Rectangle((0, 0), 1, 1, color=core.GRID),
        plt.Line2D([], [], color=core.INK, marker="|", linestyle="", markersize=12),
    ]
    names = "its score", "its own luck (average, middle 95%)", "luck if every layer were a new try"
    figure.legend(
        handles, names, loc="outside lower center", ncols=3, frameon=False, labelcolor=core.INK
    )
    return core.titled(figure, "What each reader scores, and what it would score by luck")


# The check


def check(function: Luck) -> None:
    layers, count, draws = 4, 7, 40
    # Every number says where it comes from: 100 for a layer, 10 for a state, 1 for a capital.
    where = torch.arange(layers)[:, None, None] * 100 + torch.arange(count)[:, None] * 10
    ranks = where + torch.arange(count)
    kept = ranks.clone()
    calls: list[tuple[Tensor, float]] = []

    def rule(places: Tensor) -> float:
        """Remember what it was asked, and return the share of small places."""
        assert isinstance(places, Tensor) and places.shape == (layers, count), (
            f"`rule` needs places of shape [layer, country], {[layers, count]} here. "
            f"It got {list(getattr(places, 'shape', []))}."
        )
        capital, state = places % 10, places // 10 % 10
        score = ((capital - state) % count < 3).any(0).float().mean().item()
        calls.append((places.clone(), score))
        return score

    torch.manual_seed(1)
    answer = function(ranks, rule, draws)
    assert torch.equal(ranks, kept), "Your function changed `ranks` itself."
    assert isinstance(answer, tuple | list) and len(answer) == 3, (
        "Return three things: the reader's score, the lucky scores, and one share."
    )
    score, lucky, share = answer
    right = ranks[:, torch.arange(count), torch.arange(count)]

    def is_right(places: Tensor) -> bool:
        return bool((places % 10 == places // 10 % 10).all())

    assert any(is_right(places) for places, _ in calls), (
        "Score the reader once with the right capitals: country i's state, country i's capital."
    )
    assert abs(float(score) - rule(right)) < 1e-6, (
        "The first thing to return is the score with the right capitals."
    )
    lucky = torch.as_tensor(lucky, dtype=torch.float64)
    assert lucky.shape == (draws,), f"Return {draws} lucky scores, one for each draw."
    exchanged = [call for call in calls if not is_right(call[0])]
    assert len(exchanged) >= draws // 2, "Exchange the capitals in every draw."
    for places, _ in exchanged:
        layer, state, capital = places // 100, places // 10 % 10, places % 10
        assert (layer == torch.arange(layers)[:, None]).all(), (
            "Leave the layers in their order. Only the countries are exchanged."
        )
        assert (state == state[0]).all() and (capital == capital[0]).all(), (
            "A state got different capitals at different layers. That turns every layer into a new "
            "try. Exchange once per draw, for all layers together."
        )
        assert len(state[0].unique()) == count, "Every state should be used once in each draw."
        assert len(capital[0].unique()) == count, (
            "Some capital was asked for twice. Exchange the capitals, don't draw them anew."
        )
    orders = {tuple((places[0] % 10 - places[0] // 10 % 10).tolist()) for places, _ in exchanged}
    assert len(orders) > draws // 4, "Every draw should be a new random exchange."
    scored = torch.tensor([one for _, one in exchanged], dtype=torch.float64)
    assert len(scored) == draws and torch.allclose(lucky.sort().values, scored.sort().values), (
        "The lucky scores should be what `rule` returned, one for each exchange."
    )
    wanted = (lucky >= float(score) - 1e-9).double().mean().item()
    assert not (
        abs(float(share) - (lucky > float(score) + 1e-9).double().mean().item()) < 1e-9
        and abs(float(share) - wanted) > 1e-9
    ), "Count the lucky scores that are as high as the reader's, too."
    plus_one = (wanted * draws + 1) / (draws + 1)  # some people count the reader itself
    assert min(abs(float(share) - wanted), abs(float(share) - plus_one)) < 1e-6, (
        "The last number is the share of lucky scores that are at least as high as the reader's."
    )


BROKEN = """
def broken_luck(ranks, rule, draws):
    state = torch.arange(ranks.shape[1])
    score = rule(ranks[:, state, state])

    def exchange():
        # every layer gets its own exchange
        return torch.stack([one[state, torch.randperm(len(state))] for one in ranks])

    lucky = torch.tensor([rule(exchange()) for _ in range(draws)])
    return score, lucky, (lucky >= score).float().mean().item()
"""
BROKEN_RUN = "w28b.experiment(luck=broken_luck, other_halves=False)"


if __name__ == "__main__":
    core.command("W28b", experiment, summary, draw)
