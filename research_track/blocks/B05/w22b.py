"""W22, second exercise: what makes a small circuit work in other sentences?

We prune with a second wording as an extra test. One rival adds random heads to the first circuit
if the second wording leaves more. Another takes as many heads as the two-wording circuit, ranked
by what each costs when removed alone. Four other wordings decide.
W22 has shown that an average over all prompts can hide a failure. So a circuit's score is now the
share of the margin that it keeps in its worse half of the prompts. We also count the circuits that
keep about as much as the whole model, because a circuit can overshoot, too.
"""

from __future__ import annotations

import random
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from itertools import permutations
from math import comb
from typing import Protocol

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_circuits as gpt2
from . import gpt2_core as core

Head = tuple[int, int]
Circuit = tuple[Head, ...]
Score = Callable[[Circuit], float]
Compare = Callable[..., dict[str, list[Circuit]]]

BAR, TOP = 0.8, 1.2
AGAINST = "10.7"  # a head that lowers the margin
MEASURES = "at least 80%", "80% to 120%", "distance"
RECIPES = "one wording", "both wordings", "random heads", "single removal"
# The ranking again, with a head that it leaves out. We added these after we had seen the results.
SWAPPED, ONE_MORE, EITHER_WAY = LATER = (
    "ranking, last head swapped",
    "ranking, one head more",
    "largest cost, up or down",
)
COLORS = core.MUTED, core.BLUE, core.AQUA, core.ORANGE
WORDINGS = {
    "paper": gpt2.PAPER,
    "new": gpt2.NEW,
    "third": gpt2.THIRD,
    "work": (
        "Then{first} and{second} were working at the {place}, and{repeat} decided to give the "
        "{thing} to"
    ),
    "saw": "The {place} was quiet when{first} saw{second}, so{repeat} showed the {thing} to",
    "call": (
        "Last week{first} called{second} from the {place}, and then{repeat} offered the {thing} to"
    ),
}
SEED = 22  # the prompts of the first exercise


def compare_second_wording(
    orders: Sequence[Sequence[Head]],
    prune: Callable[[Sequence[Head], Callable, float], tuple[Head, ...]],
    paper: Callable[[tuple[Head, ...]], float],
    second: Callable[[tuple[Head, ...]], float],
    sample: Callable[[Sequence[Head], int], list[Head]],
) -> dict[str, list[tuple[Head, ...]]]:
    """Find one circuit per order in four ways, and return a dictionary with four lists of circuits.
    "one wording": prune, and keep at least 0.8 in `paper`. "both wordings": prune, and keep at
    least 0.8 in `paper` and in `second`. "random heads": keep every head from "one wording".
    If "both wordings" kept more for this order, use `sample` to make up the difference uniformly
    without replacement from all remaining heads. "single removal": take the heads that cost most
    in `paper` when you remove one of the 17 and keep the other 16, as many as "both wordings"
    has for the same order.

    Each order lists all 17 heads. `prune(order, score, bar)` is the pass of the first exercise,
    repeated until nothing more comes out. `paper(kept)` and `second(kept)` say which share of the
    margin a circuit keeps in that sentence, in its worse half of the prompts.
    `sample(heads, count)` draws `count` different heads. To reproduce our draws, sample once
    per order, listing the eligible heads in that order.
    """
    one = [prune(order, paper, 0.8) for order in orders]
    both = [prune(order, lambda kept: min(paper(kept), second(kept)), 0.8) for order in orders]
    heads = sorted(orders[0])
    without = {gone: paper(tuple(head for head in heads if head != gone)) for gone in heads}
    ranked = sorted(heads, key=lambda head: without[head])
    larger = []
    for order, small, wanted in zip(orders, one, both):
        others = [head for head in order if head not in small]
        larger.append((*small, *sample(others, max(0, len(wanted) - len(small)))))
    return {
        "one wording": one,
        "both wordings": both,
        "random heads": larger,
        "single removal": [tuple(ranked[: len(wanted)]) for wanted in both],
    }


def with_a_brake(
    both: Sequence[Circuit], heads: Sequence[Head], paper: Score
) -> dict[str, list[Circuit]]:
    """Start with as many heads as "both wordings" kept. Add the lowest-ranked head in `paper`,
    or use it in place of the last head selected. The third recipe ranks heads by the size of
    their cost, up or down."""
    heads = sorted(heads)
    cost = {gone: 1 - paper(tuple(head for head in heads if head != gone)) for gone in heads}
    ranked = sorted(heads, key=lambda head: -cost[head])
    strongest = sorted(heads, key=lambda head: -abs(cost[head]))
    brake, sizes = ranked[-1], [len(one) for one in both]
    found = {
        SWAPPED: [{*ranked[: max(0, size - 1)], brake} for size in sizes],
        ONE_MORE: [{*ranked[:size], brake} for size in sizes],
        EITHER_WAY: [strongest[:size] for size in sizes],
    }
    return {name: [tuple(sorted(one)) for one in some] for name, some in found.items()}


# The experiment


class Sentence(Protocol):
    """Runs circuits on some prompts in one sentence. `gpt2.Circuit` is one of these."""

    def margins(self, kept: Circuit) -> Tensor: ...

    def halves(self, kept: Circuit) -> list[float]: ...


def worse_half(sentence: Sentence) -> Score:
    """The first name repeats in half of the prompts. In which half does a circuit keep less?"""
    return lambda kept: min(sentence.halves(kept))


class Unknown(Exception):
    """A circuit without a score yet."""


def warm_up(sentences: Sequence[gpt2.Circuit], orders: Sequence[Sequence[Head]]) -> None:
    """Only for speed: prune in all orders side by side, so that they share batches. The sentences
    remember these runs, and the same questions cost almost nothing afterwards."""
    known: dict[Circuit, float] = {}

    def score(kept: Circuit) -> float:
        if kept not in known:
            raise Unknown(kept)
        return known[kept]

    waiting = list(orders)
    while waiting:
        stopped, unknown = [], set()
        for order in waiting:
            try:
                gpt2.prune_until_stable(order, score, BAR)
            except Unknown as error:
                stopped.append(order)
                unknown.add(error.args[0])
        for sentence in sentences:
            sentence.prepare(sorted(unknown))
        known |= {kept: min(worse_half(one)(kept) for one in sentences) for kept in unknown}
        waiting = stopped


def ends(draws: Tensor) -> list[float]:
    return draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()


def judge(
    found: Mapping[str, Sequence[Circuit]],
    tests: Mapping[str, Sentence],
    heads: Sequence[Head],
    second: Tensor,
    draws: int = 4000,
) -> dict[str, dict]:
    """Score every circuit in the wordings that nobody pruned with. With all `heads`, the model is
    whole. `second` marks the prompts that repeat their second name. The intervals resample the prompts and the orders. All recipes and
    wordings share each draw, so differences between them are paired."""
    circuits = sorted({tuple(sorted(one)) for some in found.values() for one in some})
    orders = len(found["one wording"])
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(orders, (draws, orders), generator=generator)
    weights = []  # how often each prompt counts: once, and then in each draw
    for half in (~second, second):
        size = int(half.sum())
        again = torch.randint(size, (draws, size), generator=generator)
        counts = torch.zeros(draws, size).scatter_add(1, again, torch.ones(draws, size))
        weights.append(torch.cat([torch.ones(1, size), counts]))

    table = []
    for sentence in tests.values():
        margins = torch.stack([sentence.margins(one) for one in circuits], 1)
        whole = sentence.margins(tuple(sorted(heads)))[:, None]
        shares = [
            (weight @ margins[half]) / (weight @ whole[half])
            for weight, half in zip(weights, (~second, second), strict=True)
        ]
        table.append(torch.stack(shares))
    kept = torch.stack(table).double()  # [wording, half, 1 + draws, circuit]
    low, high = kept.amin(1), kept.amax(1)
    rows = {  # [1 + draws, circuit]
        "at least 80%": (low >= BAR).double().mean(0),
        "80% to 120%": ((low >= BAR) & (high <= TOP)).double().mean(0),
        "distance": (kept - 1).abs().mean((0, 1)),
    }
    places = {
        name: torch.tensor([circuits.index(tuple(sorted(one))) for one in some])
        for name, some in found.items()
    }
    # [1 + draws] for each recipe and measure
    scores = {
        name: {
            key: torch.cat([row[:1, place].mean(1), row[1:, place].gather(1, picks).mean(1)])
            for key, row in rows.items()
        }
        for name, place in places.items()
    }

    def with_interval(values: Tensor) -> dict:
        return {"mean": values[0].item(), "interval": ends(values[1:])}

    return {
        name: {
            "circuits": [[f"{layer}.{head}" for layer, head in sorted(one)] for one in some],
            "different": len(set(places[name].tolist())),
            "size": sum(map(len, some)) / orders,
            "kept": {
                wording: kept[row, :, 0, places[name]].T.tolist()
                for row, wording in enumerate(tests)
            },
        }
        | {
            key: with_interval(values)
            | {"ahead of both wordings": with_interval(values - scores["both wordings"][key])}
            for key, values in scores[name].items()
        }
        for name, some in found.items()
    }


@torch.no_grad()
def experiment(
    compare_second_wording: Compare = compare_second_wording,
    second: str = "third",
    orders: int = 16,
    count: int = 48,
) -> dict:
    """Find circuits with one wording or with two, then test them in four other wordings."""
    pruning, *testing, calibration = gpt2.deal(*[count] * 4, seed=SEED)
    testing = [item for items in testing for item in items]
    paper, other = (
        gpt2.Circuit(pruning, calibration, WORDINGS[name]) for name in ("paper", second)
    )
    tests = {
        name: gpt2.Circuit(testing, calibration, wording)
        for name, wording in WORDINGS.items()
        if name not in ("paper", second)
    }
    rng = random.Random(0)
    schedule = [rng.sample(gpt2.CANDIDATES, len(gpt2.CANDIDATES)) for _ in range(orders)]
    warm_up([paper], schedule)
    warm_up([paper, other], schedule)
    one, two = worse_half(paper), worse_half(other)
    found = compare_second_wording(schedule, gpt2.prune_until_stable, one, two, rng.sample)
    found = {name: [tuple(sorted(one)) for one in found[name]] for name in RECIPES}
    heads = gpt2.CANDIDATES
    cost = {gone: 1 - one(tuple(head for head in heads if head != gone)) for gone in heads}
    later = with_a_brake(found["both wordings"], heads, one)
    for test in tests.values():
        test.prepare(circuit for some in (found | later).values() for circuit in some)
    repeats_second = torch.tensor([item.slot == 1 for item in testing])
    judged = judge(found | later, tests, heads, repeats_second)
    return {
        "second wording": second,
        "orders": orders,
        "prompts": {"pruning": len(pruning), "testing": len(testing)},
        "cost alone": {
            f"{layer}.{head}": cost[layer, head]
            for layer, head in sorted(heads, key=cost.__getitem__, reverse=True)
        },
        "recipes": {name: judged[name] for name in RECIPES},
        "with a head that pushes back": {name: judged[name] for name in later},
    }


# What we print and draw


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def points(row: dict) -> str:
    """A number of percentage points with its interval."""
    low, high = (f"{100 * end:.0f}" for end in row["interval"])
    return f"{100 * row['mean']:.0f} [{low}, {high}]"


def measured(recipes: dict, measures: Sequence[str]) -> list[str]:
    """One table for the recipes, and one for how far they are ahead of "both wordings"."""
    return [
        f"{'circuits from':<27}{'heads':>7}{'different':>11}"
        + "".join(f"{measure:>18}" for measure in measures),
        *(
            f"{name:<27}{row['size']:>7.1f}{row['different']:>11}"
            + "".join(f"{points(row[measure]):>18}" for measure in measures)
            for name, row in recipes.items()
        ),
        "",
        "ahead of both wordings, in points",
        *(
            f"{name:<45}"
            + "".join(f"{points(row[key]['ahead of both wordings']):>18}" for key in measures)
            for name, row in recipes.items()
            if name != "both wordings"
        ),
        "",
    ]


def summary(result: dict) -> str:
    """Every number of the guide's first answer. The guide then asks for another way to count, so
    those numbers wait in `second_summary`."""
    recipes, prompts = result["recipes"], result["prompts"]
    tests = list(recipes["one wording"]["kept"])
    lines = [
        (
            f"{result['orders']} orders, {prompts['pruning']} prompts for pruning and "
            f"{prompts['testing']} for testing, second wording: {result['second wording']}"
        ),
        "",
        *measured(recipes, MEASURES[:1]),
        f"at least 80%: the share of checks where a circuit keeps {percent(BAR)} or more of the",
        "    margin in both halves of the prompts. A check is one circuit in one wording.",
        "",
        "at least 80% in " + ", ".join(tests) + ":",
        *(
            f"    {name}: "
            + ", ".join(
                f"{sum(min(halves) >= BAR for halves in kept)} of {len(kept)}"
                for kept in row["kept"].values()
            )
            for name, row in recipes.items()
        ),
    ]
    return "\n".join(lines)


def second_summary(result: dict) -> str:
    """Every number of the guide's second answer."""
    later = result["with a head that pushes back"]

    def in_band(row: dict) -> str:
        counts = []
        for wording, pairs in row["kept"].items():
            hits = sum(min(pair) >= BAR and max(pair) <= TOP for pair in pairs)
            counts.append(f"{wording} {hits} of {len(pairs)}")
        return ", ".join(counts)

    lines = [
        *measured(result["recipes"], MEASURES[1:]),
        f"80% to 120%: a circuit fails below {percent(BAR)} and above {percent(TOP)}.",
        "distance: how far a circuit is from 100%, in points, averaged over both halves.",
        "",
        f"circuits with head {AGAINST}:",
        "    "
        + ", ".join(
            f"{name}: {sum(AGAINST in one for one in row['circuits'])} of {result['orders']}"
            for name, row in result["recipes"].items()
        ),
        "What it costs to remove one head alone in the paper's sentence, in points: "
        + ", ".join(f"{head} {100 * cost:+.0f}" for head, cost in result["cost alone"].items()),
        "",
        (
            f"Add or swap in the lowest-ranked head, {list(result['cost alone'])[-1]}, "
            "or rank by absolute cost. We tried these after seeing the results."
        ),
        "",
        *measured(later, MEASURES),
        "Checks inside the band, counting the rounded margins in each sentence",
        *(f"    {name}: {in_band(row)}" for name, row in later.items()),
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One panel per wording that nobody pruned with, one line per circuit."""
    recipes = result["recipes"]
    tests = list(recipes["one wording"]["kept"])
    figure, axes = plt.subplots(
        1, len(tests), figsize=(8.6, 4.6), sharey=True, sharex=True, layout="constrained"
    )
    colors = dict(zip(RECIPES, COLORS, strict=True))
    for axis, wording in zip(axes, tests, strict=True):
        axis.axvspan(100 * BAR, 100 * TOP, color=core.GRID, alpha=0.6, linewidth=0)
        for y, (name, row) in enumerate(recipes.items()):
            pairs = sorted(sorted(halves) for halves in row["kept"][wording])
            for place, (low, high) in enumerate(pairs):
                height = y + 0.7 * (place / max(1, len(pairs) - 1) - 0.5)
                axis.plot([100 * low, 100 * high], [height] * 2, color=colors[name], linewidth=1.1)
                axis.plot(100 * low, height, "o", color=colors[name], markersize=3.6)
        axis.set_title(wording, loc="left", fontsize=11, color=core.INK)
        core.style(axis)
    axes[0].set_yticks(range(len(recipes)), [name.capitalize() for name in recipes], color=core.INK)
    axes[0].set_ylim(len(recipes) - 0.5, -0.5)
    figure.supxlabel(
        "Margin kept, from the worse half of the prompts (dot) to the better half (%)",
        color=core.MUTED,
        fontsize=10,
    )
    return core.titled(figure, "Which circuits also work in other sentences?")


# The check


def check(function: Compare) -> None:
    # Each of seven invented heads adds to the margin or takes from it, in percent. But 9.0 and 9.1
    # do the same job: while both are there, the weaker one adds nothing.
    heads = [(7, 0), (7, 1), (8, 0), (8, 1), (9, 0), (9, 1), (10, 0)]
    in_paper = dict(zip(heads, (10, 25, -20, 35, 55, 35, -5), strict=True))
    in_second = dict(zip(heads, (-5, -20, 50, 35, 50, 45, -10), strict=True))
    orders = [
        [heads[place] for place in order]
        for order in (
            (3, 2, 4, 6, 0, 1, 5),
            (6, 2, 1, 4, 0, 5, 3),
            (4, 6, 1, 3, 5, 0, 2),
            (5, 1, 0, 3, 2, 6, 4),
            (0, 1, 2, 3, 4, 5, 6),  # add just one head
            (2, 3, 5, 4, 6, 1, 0),  # same size, different heads
            (1, 2, 3, 4, 0, 5, 6),  # add three heads
        )
    ]

    def share(worth: dict[Head, int], kept: Circuit) -> float:
        twice = min(worth[9, 0], worth[9, 1]) if {(9, 0), (9, 1)} <= set(kept) else 0
        return (sum(worth[head] for head in kept) - twice) / 100

    def paper(kept: Circuit) -> float:
        return share(in_paper, kept)

    def second(kept: Circuit) -> float:
        return share(in_second, kept)

    def pruned(score: Score) -> list[Circuit]:
        return [gpt2.prune_until_stable(order, score, BAR) for order in orders]

    one = pruned(paper)
    both = pruned(lambda kept: min(paper(kept), second(kept)))
    in_turn = [
        gpt2.prune_until_stable([head for head in order if head in kept], second, BAR)
        for order, kept in zip(orders, one, strict=True)
    ]
    averaged = pruned(lambda kept: (paper(kept) + second(kept)) / 2)

    def top(cost: Callable[[Head], float]) -> list[Circuit]:
        """As many heads as in "both wordings", those with the largest `cost` first."""
        ranked = sorted(heads, key=cost, reverse=True)
        return [tuple(sorted(ranked[: len(wanted)])) for wanted in both]

    def without(head: Head, score: Score) -> float:
        return score(tuple(other for other in heads if other != head))

    ranked = top(lambda head: -without(head, paper))

    def check_answers(score: Score) -> list[Circuit]:
        rng = random.Random(0)

        def sample(options: Sequence[Head], count: int) -> list[Head]:
            assert count >= 0, (
                f"You draw {count} heads. In this order, \"both wordings\" is smaller than the "
                "circuit you start from. Then leave that one as it is."
            )
            assert count <= len(options), f"You draw {count} of {len(options)} heads."
            return rng.sample(list(options), count)

        answer = function(
            [list(order) for order in orders], gpt2.prune_until_stable, paper, score, sample
        )
        assert isinstance(answer, dict) and set(answer) == set(RECIPES), (
            f"Return a dictionary with the keys {', '.join(map(repr, RECIPES))}."
        )
        assert all(len(answer[name]) == len(orders) for name in RECIPES), (
            "Return one circuit per order in each of the four lists."
        )
        found = {name: [tuple(sorted(one)) for one in answer[name]] for name in RECIPES}
        assert found["one wording"] == one, (
            'Not yet. A circuit of "one wording" keeps at least 0.8 of the margin in `paper`.'
        )
        for wrong, message in (
            (
                averaged,
                (
                    "You prune with the average of two scores. Then 1.2 in one wording makes up "
                    "for 0.4 in the other. Each wording has to reach 0.8 on its own."
                ),
            ),
            (pruned(second), '"both wordings" has to pass in `paper`, too.'),
            (one, '"both wordings" has to pass in `second`, too.'),
            (
                in_turn,
                (
                    "You prune for one wording, and then prune the result for the other. That can "
                    "break the first promise. Ask for both each time a head might go."
                ),
            ),
        ):
            assert found["both wordings"] != wrong, message
        assert found["both wordings"] == both, (
            'Not yet. A circuit of "both wordings" keeps at least 0.8 in `paper` and in `second`.'
        )
        check_random_heads(found["random heads"], one, both)
        for wrong, message in (
            (top(lambda head: without(head, paper)), "You kept the heads that cost least."),
            (
                top(lambda head: paper((head,))),
                "You ranked the heads by what each one keeps alone. Remove one and keep the rest.",
            ),
            (
                top(lambda head: abs(1 - without(head, paper))),
                "Removing some heads raises the score. Those cost nothing, so they come last.",
            ),
            (top(lambda head: -without(head, second)), "Rank the heads in `paper`."),
        ):
            assert found["single removal"] != wrong, message
        assert [*map(len, found["single removal"])] == [*map(len, both)], (
            '"single removal" should be as large as "both wordings" for the same order.'
        )
        assert found["single removal"] == ranked, (
            'Not yet. "single removal" compares seven scores here: all heads but one, in `paper`. '
            "It keeps the heads with the lowest of them."
        )
        return found["random heads"]

    controls = check_answers(second)
    for order, small, wanted in zip(orders, one, both, strict=True):
        if len(wanted) > len(small):
            _check_uniform_draw(function, order, paper, second, small, wanted)

    # Keep every pruning decision and the seed fixed, but hide the second wording's scores.
    assert check_answers(lambda kept: float(second(kept) >= BAR)) == controls, (
        "Hiding the scores in the second sentence changed your random heads even though every "
        "circuit still passed or failed as before. Use only the size of the two-wording circuit."
    )


def check_random_heads(
    found: Sequence[Circuit], one: Sequence[Circuit], both: Sequence[Circuit]
) -> None:
    for small, wanted, larger in zip(one, both, found, strict=True):
        if len(wanted) < len(small):
            assert tuple(sorted(larger)) == small, (
                f'Keep all {len(small)} heads you get from `paper` here. "both wordings" kept '
                f'only {len(wanted)}, so leave the one-wording circuit unchanged.'
            )
        assert set(small) <= set(larger), (
            "Keep every head you get from `paper` in the one-wording circuit. "
            "Then add random heads if needed."
        )
        assert len(set(larger)) == len(larger), (
            "You added a head that the circuit already has. Draw from the others."
        )
        goal = max(len(small), len(wanted))
        assert len(larger) == goal, (
            f'For one order, "one wording" leaves {len(small)} heads and "both wordings" '
            f'{len(wanted)}. "random heads" should then have {goal}, and yours has {len(larger)}.'
        )


def _check_uniform_draw(
    function: Compare,
    order: list[Head],
    paper: Score,
    second: Score,
    small: Circuit,
    wanted: Circuit,
) -> None:
    """Isolate one order so that a draw for another circuit can't hide a missing head."""
    eligible = set(order) - set(small)

    def additions(priority: Circuit) -> frozenset[Head]:
        drawn: set[Head] = set()

        def sample(options: Sequence[Head], count: int) -> list[Head]:
            assert 0 <= count <= len(options), f"You draw {count} of {len(options)} heads."
            pool = set(options)
            assert len(pool) == len(options) and pool in (eligible, eligible - drawn), (
                "Give `sample` every eligible head exactly once. Only leave out heads you already "
                "have. The second sentence can set the size but can't choose the candidates."
            )
            # Use this shuffle however the learner orders the pool or splits up the draw.
            # Serve unseen heads first for learners drawing one at a time.
            remaining = [head for head in priority if head in pool]
            picks = sorted(remaining, key=lambda head: head in drawn)[:count]
            drawn.update(picks)
            return picks

        answer = function([order.copy()], gpt2.prune_until_stable, paper, second, sample)
        larger = answer["random heads"]
        check_random_heads(larger, [small], [wanted])
        extra = frozenset(larger[0]) - set(small)
        assert extra <= drawn, "Draw the extra heads with `sample` and use the ones it returns."
        return extra

    # At most five eligible heads here. Under all shuffles, every subset should occur equally often.
    counts = Counter(additions(shuffle) for shuffle in permutations(sorted(eligible)))
    ways = comb(len(eligible), len(wanted) - len(small))
    assert ways == 1 or len(counts) > 1, (
        "You added the same extra heads for every shuffle. Did you sort the draw before choosing?"
    )
    assert len(counts) == ways and len(set(counts.values())) == 1, (
        "Every set of extra heads should be equally likely. Keep the draw without ranking it "
        "or consulting the second sentence."
    )


BROKEN = '''
def broken_compare_second_wording(orders, prune, paper, second, sample):
    def average(kept):
        return (paper(kept) + second(kept)) / 2

    one = [prune(order, paper, 0.8) for order in orders]
    both = [prune(order, average, 0.8) for order in orders]
    heads = sorted(orders[0])
    without = {gone: paper(tuple(head for head in heads if head != gone)) for gone in heads}
    ranked = sorted(heads, key=lambda head: without[head])
    larger = []
    for order, small, wanted in zip(orders, one, both):
        others = [head for head in order if head not in small]
        larger.append((*small, *sample(others, max(0, len(wanted) - len(small)))))
    return {
        "one wording": one,
        "both wordings": both,
        "random heads": larger,
        "single removal": [tuple(ranked[: len(wanted)]) for wanted in both],
    }
'''
BROKEN_RUN = "w22b.experiment(compare_second_wording=broken_compare_second_wording, orders=8)"


if __name__ == "__main__":
    if "--second" in sys.argv:
        print(second_summary(core.saved("W22b")))
    else:
        core.command("W22b", experiment, summary, draw)
        print("\nFor the second question, add --second. It reads the saved result.")
