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
NEARBY = "capitals exchanged only within a region"
REGIONS = {
    "Europe": """France Italy Germany Spain Russia Greece Poland Austria Ireland Sweden Norway
        Denmark Finland Portugal Ukraine Hungary Belgium England Netherlands Switzerland Scotland
        Wales""",
    "North Africa to Pakistan": """Egypt Turkey Iran Iraq Syria Pakistan Afghanistan Lebanon Libya
        Tunisia Israel""",
    "India to Australia": "Japan China Thailand Indonesia Australia India Philippines Korea",
    "The Americas": "Cuba Peru Canada Chile Jamaica",
}

Luck = Callable[..., tuple[float, Tensor, float]]


def luck(ranks: Tensor, rule: Callable[[Tensor], float], draws: int) -> tuple[float, Tensor, float]:
    """Score a reader, and find out what the same reader would score by luck. `ranks[l, i, j]` is
    the place of country `j`'s capital when the reader reads country `i`'s state at layer `l`.
    `rule` takes places of shape `[layer, country]` and returns one score. Score the right capitals
    first. Then deal out the capitals once each in a fresh, uniformly random order for each draw.
    Any country may keep its own capital by chance. Give the lucky reader exactly as many real tries
    as yours. Return the reader's score, the lucky scores as one tensor, and the number of draws
    that match or beat the reader's score divided by `draws`.
    """
    state = torch.arange(ranks.shape[1])
    score = rule(ranks[:, state, state])
    lucky = torch.tensor(
        [rule(ranks[:, state, torch.randperm(len(state))]) for _ in range(draws)],
        dtype=torch.float64,
    )
    return score, lucky, (lucky >= score).sum().item() / draws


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
    """Does the score exceed the 95th percentile? Use the same exchanges every time."""
    own, orders = torch.arange(ranks.shape[1]), exchanges(ranks.shape[1])
    lucky = (ranks[:, own, orders] < k).any(0).double().mean(-1)
    score = (ranks[:, own, own] < k).any(0).double().mean()
    return bool(score > lucky.quantile(0.95))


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
    # Compare in the learner's precision so that converting to percentages cannot break a tie.
    if not isinstance(lucky, Tensor):
        lucky = torch.as_tensor(lucky, dtype=torch.float64)
    as_high = int((lucky >= float(score)).sum())
    assert lucky.shape == (draws,) and math.isclose(float(share), as_high / draws, rel_tol=1e-7), (
        "Count the draws that match or beat the reader and divide by the number of draws."
    )
    lucky = 100 * lucky.double()
    layers, count, _ = ranks.shape
    average = lucky.mean().item()
    return {
        "layers": layers,
        "top": k,
        "score": 100 * float(score),
        "luck, average": average,
        "luck, 95th percentile": lucky.quantile(0.95).item(),
        "luck, middle 95%": lucky.quantile(torch.tensor([0.025, 0.975]).double()).tolist(),
        "share of lucky scores as high": as_high / draws,
        # The notebook rounds shares to three decimals. Larger runs also need the exact count.
        **({"lucky scores as high": as_high} if draws > 1000 else {}),
        "independent tries would give": independent_tries(layers, k, count),
        "like this many independent tries": like_tries(average, k, count),
    }


def within_regions(ranks: Tensor, k: int, names: Sequence[str], draws: int) -> dict:
    """Deal the capitals independently within each region, keeping all layers together.

    Keep one complete assignment per draw. Combining four lists of scores by index would
    accidentally pair the luckiest draws if a learner returned each list in sorted order.
    """
    generator = torch.Generator().manual_seed(0)
    countries = torch.arange(len(names))
    orders = torch.full((draws, len(names)), -1, dtype=torch.long)
    for region in REGIONS.values():
        members = region.split()
        rows = [i for i, name in enumerate(names) if name in members]
        if rows:
            deals = torch.stack(
                [torch.randperm(len(rows), generator=generator) for _ in range(draws)]
            )
            orders[:, rows] = countries[rows][deals]
    assert (orders >= 0).all(), "Every country needs a region."
    hits = (ranks < k).any(0)
    score = int(hits.diagonal().sum())
    lucky = hits[countries, orders].sum(1)
    as_high = int((lucky >= score).sum())
    return {
        "score": 100 * score / len(names),
        "luck, average": 100 * int(lucky.sum()) / (draws * len(names)),
        "luck, 95th percentile": 100 * lucky.double().quantile(0.95).item() / len(names),
        "share of lucky scores as high": as_high / draws,
        **({"lucky scores as high": as_high} if draws > 1000 else {}),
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
    the countries in other ways. The regional control and the other splits use our own exchanges.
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
        nearby = {f"{LOGIT}, nine depths, top {k}": (places[LOGIT], k) for k in (K, 1)}
        nearby[logit_case(first, K)] = places[LOGIT][:first], K
        result["models"][name] = {
            "countries": len(countries.capitals),
            "of": len(push.CAPITALS),
            "blocks run": depths,
            "cases": {
                case: one_case(luck, recall, ranks, k, draws) for case, (ranks, k) in cases.items()
            },
            NEARBY: {
                case: within_regions(ranks, k, list(countries.pairs), draws)
                for case, (ranks, k) in nearby.items()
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

    def measured(case: str, one: dict) -> str:
        as_high = one.get(
            "lucky scores as high", round(one["share of lucky scores as high"] * draws)
        )
        return (
            f"  {case:<36}{percent(one['score']):>7}{percent(one['luck, average']):>10}"
            f"{percent(one['luck, 95th percentile']):>17}{as_high:>9,}"
        )

    lines = [f"Only the capitals compete, best layer for each country, {draws:,} exchanges"]
    for name, row in result["models"].items():
        lines += [
            "",
            f"{name}, {row['countries']} of {row['of']} countries, blocks run: {row['blocks run']}",
            (
                f"  {'':<36}{'score':>7}{'own luck':>10}{'95th percentile':>17}{'as high':>9}"
                f"{'new tries':>11}{'like':>12}"
            ),
        ]
        for case, one in row["cases"].items():
            lines.append(
                f"{measured(case, one)}{percent(one['independent tries would give']):>11}"
                f"{one['like this many independent tries']:>6.1f} tries"
            )
        lines += [
            f"  {case}: above its 95th percentile in {count} of {SPLITS} splits into halves"
            for case, count in row[ABOVE].items()
        ]
        if NEARBY in row:
            lines += [
                f" {NEARBY} (our own draws)",
                *(measured(*one) for one in row[NEARBY].items()),
            ]
    lines += [
        "",
        "'own luck' is the average score after an exchange.",
        "Many exchanges can tie at the 95th percentile.",
        "'as high' counts all exchanges that match or beat the reader, including ties.",
        "'new tries' gives the luck of a reader whose layers are independent.",
        "'like' tells you how many independent tries would give this reader's luck.",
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
        """One capital wins per state. The diagonal gets one hit, so draws can tie or beat it."""
        assert isinstance(places, Tensor) and places.shape == (layers, count), (
            f"`rule` needs places of shape [layer, country], {[layers, count]} here. "
            f"It got {list(getattr(places, 'shape', []))}."
        )
        capital, state = places % 10, places // 10 % 10
        score = (capital == 2 * state % count).any(0).float().mean().item()
        calls.append((places.clone(), score))
        return score

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(22)  # includes the identity for torch.randperm
        answer = function(ranks, rule, draws)
    assert torch.equal(ranks, kept), "Your function changed `ranks` itself."
    assert isinstance(answer, tuple | list) and len(answer) == 3, (
        "Return three things: the reader's score, the lucky scores, and one share."
    )
    score, lucky, share = answer
    lucky = torch.as_tensor(lucky, dtype=torch.float64)
    assert lucky.shape == (draws,), f"Return {draws} lucky scores, one for each draw."

    def assignment(places: Tensor) -> Tensor:
        """Read off each state's capital, even if the learner shuffled the states."""
        layer, state, capital = places // 100, places // 10 % 10, places % 10
        assert (layer == torch.arange(layers)[:, None]).all(), (
            "Leave the layers in their order. Only the countries are exchanged."
        )
        assert (state == state[0]).all() and (capital == capital[0]).all(), (
            "A state got different capitals at different layers. That turns every layer into a new "
            "try. Exchange once per draw, for all layers together."
        )
        assert torch.equal(state[0].sort().values, torch.arange(count)), (
            "Every state should be used once in each draw."
        )
        assert torch.equal(capital[0].sort().values, torch.arange(count)), (
            "Some capital was asked for twice. Exchange the capitals, don't draw them anew."
        )
        return capital[0, state[0].argsort()]

    own = torch.arange(count)
    orders = [assignment(places) for places, _ in calls]
    observed = next((i for i, order in enumerate(orders) if torch.equal(order, own)), None)
    assert observed is not None, (
        "Score the reader once with the right capitals: country i's state, country i's capital."
    )
    # Remove just the observation. Any other identity permutations are genuine draws.
    orders.pop(observed)
    _, right = calls.pop(observed)
    assert abs(float(score) - right) < 1e-6, (
        "The first thing to return is the score with the right capitals."
    )
    assert len(orders) == draws, "Call `rule` once for the reader and once for each draw."
    deals = torch.stack(orders)
    # These are checks for common mistakes, not a proof of uniform sampling. We don't expect
    # every state to keep its own capital at least once in just 40 draws.
    assert (deals != own).any(), "Exchange the capitals in every draw."
    assert len(deals.unique(dim=0)) > draws // 4, "Every draw should be a new random exchange."
    assert (deals != deals[0]).any(0).all(), (
        "One state got the same capital in every draw. Include every country in the shuffle."
    )
    assert (deals == own).any(), (
        "No state ever kept its own capital. Let this happen by chance when you shuffle."
    )
    scored = torch.tensor([one for _, one in calls], dtype=torch.float64)
    assert torch.allclose(lucky.sort().values, scored.sort().values, rtol=0, atol=1e-6), (
        "The lucky scores should be what `rule` returned, one for each exchange."
    )
    wanted = (scored >= right).double().mean().item()
    strict = (scored > right).double().mean().item()
    assert strict == wanted or not math.isclose(float(share), strict, rel_tol=1e-7), (
        "Count the lucky scores that are as high as the reader's, too."
    )
    assert math.isclose(float(share), wanted, rel_tol=1e-7), (
        "Count the lucky scores at least as high as the reader's and divide by `draws`. "
        "Leave the original observation out of both counts."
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
