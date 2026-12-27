"""W41: how far does a loop get with each pass?

One transformer block, applied several times, has to find the end of every card's trail. We train
it with three passes, then stop it earlier or let it run on, on trails twice as long.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import core
from .loops import NAMES, Cards, Network, Think, deal, one_block_per_pass, places, train, walk

LONG = 16  # cards per trail in the test, twice as many as in training
PASSES = range(1, 7)
FAR = range(9, LONG)  # steps from the end that no pass in training ever needed
LOOP, FORGETS = "one block in a loop", "the loop, forgetting"
UNTIED, SMALL = "three blocks", "three small blocks"


def think(block: Callable, start: Tensor, passes: int, reset: bool = False) -> list[Tensor]:
    """Apply the same block `passes` times. Return the start and the state after every pass.

    `start` is [map, card, width], and `block` turns such a state into the next one. With
    `reset`, every pass begins from the start again, so that nothing is carried over.
    """
    states = [start]
    for _ in range(passes):
        states.append(block(start if reset else states[-1]))
    return states


def by_steps(said: Tensor, end: Tensor, steps: Tensor) -> list[float]:
    """The share of right answers at each distance: 0, 1, 2, ... steps from the end.

    All three inputs are [map, card]: the name that the network says for a card, the name of its
    trail's end, and how many steps away that end is. Return one share for every distance, from 0
    to the largest one in `steps`.
    """
    right = said == end
    return [right[steps == k].float().mean().item() for k in range(int(steps.max()) + 1)]


def lazy_guess(cards: Cards) -> Tensor:
    """Follow no arrow at all: answer every card with the first one that points to itself."""
    first_end = (cards.name == cards.points_to).int().argmax(1, keepdim=True)
    return cards.name.gather(1, first_end).expand_as(cards.name)


@cache
def trained_loop(seed: int = 0) -> Network:
    """The loop of this week, trained with three passes. W42 looks inside it."""
    return train(think, seed=seed)


def test_cards(length: int = LONG, maps: int = 256) -> Cards:
    return deal(maps, 4, length, torch.Generator().manual_seed(41))


def shares_right(
    network: Network, states: list[Tensor], cards: Cards, by_steps: Callable
) -> list[list[float]]:
    """One row per pass, from the first."""
    said = [network.read(state).argmax(-1) for state in states]
    return [by_steps(said[passes], cards.end, cards.steps) for passes in PASSES]


def reach(shares: list[float], enough: float = 0.8) -> int:
    """The farthest distance at which 80% are right, there and at every shorter distance."""
    return next((k for k, share in enumerate(shares) if share < enough), len(shares)) - 1


def far_share(shares: list[float]) -> float:
    return sum(shares[steps] for steps in FAR) / len(FAR)


@torch.no_grad()
def looks_ahead(loop: Network, cards: Cards, states: list[Tensor]) -> list[float]:
    """In pass 1, 2, 3, 4: how much a far card looks at the card it points to at that moment.

    That card is 1, 2, 4 and 8 steps ahead. We take the head that looks there most.
    """
    place, path, rows = places(cards), walk(cards, 8), []
    far = cards.steps >= min(FAR)
    for index in range(4):
        target = place.gather(1, path[:, :, 2**index])[:, None, :, None]
        looks = loop.blocks[0].attention(states[index])
        looks = looks.gather(-1, target.expand(-1, looks.shape[1], -1, 1))[..., 0]
        rows.append(looks.transpose(1, 2)[far].mean(0).max().item())
    return rows


def as_on_arrival(states: list[Tensor], cards: Cards) -> Tensor:
    """The state after pass 3, but with every finished card as it was when it had just arrived.

    Cards up to 2 steps from their end arrive in pass 1, cards up to 4 in pass 2, up to 8 in pass 3.
    """
    arrival = torch.ones_like(cards.steps) + (cards.steps > 2) + (cards.steps > 4)
    return torch.stack(states)[
        arrival, torch.arange(len(cards.name))[:, None], range(arrival.shape[1])
    ]


@torch.no_grad()
def experiment(
    think: Think = think, by_steps: Callable = by_steps, seeds: Iterable[int] = range(8)
) -> dict:
    """Train the loop and its rivals with three passes, then run each for one to six."""
    cards, seeds = test_cards(), list(seeds)
    runs = {name: [] for name in (LOOP, FORGETS, UNTIED, SMALL)}
    onward = {UNTIED: [], SMALL: []}
    looks, shown = [], None
    for seed in seeds:
        loop = train(think, seed=seed)
        start, block = loop.start(cards), loop.blocks[0]
        states = think(block, start, max(PASSES))
        runs[LOOP].append(shares_right(loop, states, cards, by_steps))
        looks.append(looks_ahead(loop, cards, states))
        shown = shown or example(loop, states, cards)
        states = think(block, start, max(PASSES), reset=True)
        runs[FORGETS].append(shares_right(loop, states, cards, by_steps))
        for name, width in ((UNTIED, 64), (SMALL, 36)):
            rival = train(think, blocks=3, width=width, seed=seed)
            start, blocks = rival.start(cards), list(rival.blocks)
            states = one_block_per_pass(blocks)(None, start, max(PASSES))
            runs[name].append(shares_right(rival, states, cards, by_steps))
            # The other way to go on: use the last block again and again
            states = one_block_per_pass([*blocks, *[blocks[-1]] * 3])(None, start, max(PASSES))
            onward[name].append(shares_right(rival, states, cards, by_steps))
    fourth = {name: [far_share(run[3]) for run in rows] for name, rows in runs.items()}
    for name, rows in onward.items():
        fourth[f"{name}, repeating the last"] = [far_share(run[3]) for run in rows]
    return {
        "seeds": seeds,
        "weights": {
            name: sum(p.numel() for p in Network(blocks, width).blocks.parameters())
            for name, blocks, width in ((LOOP, 1, 64), (UNTIED, 3, 64), (SMALL, 3, 36))
        },
        "right": {name: torch.tensor(rows).mean(0).tolist() for name, rows in runs.items()},
        "fourth pass, every seed": {
            LOOP: [run[3] for run in runs[LOOP]],
            UNTIED: [run[3] for run in runs[UNTIED]],
        },
        "fourth pass, far cards": fourth,
        "looks at the card it points to": looks,
        "lazy guess": (lazy_guess(cards) == cards.end).float().mean().item(),
        "example": shown,
    }


def example(loop: Network, states: list[Tensor], cards: Cards) -> dict:
    """One long trail, and how many steps ahead each of its cards points after each pass."""
    row = 0
    first = int((cards.steps[row] == LONG - 1).nonzero()[0])
    trail = walk(cards, LONG - 1)[row, first]
    order = places(cards)[row][trail]
    said = [loop.read(state[row, order]).argmax(-1) for state in states]
    said[0] = cards.points_to[row, order]
    position = {name: index for index, name in enumerate(trail.tolist())}
    return {
        "trail": [NAMES[name] for name in trail.tolist()],
        "points to": [[position.get(name, -1) for name in names.tolist()] for names in said[:5]],
    }


def table(rows: dict[str, list[list[float]]]) -> list[str]:
    """Right answers by distance: one block of lines per network, one line per pass."""
    head = "".join(f"{steps:>4}" for steps in range(LONG))
    lines = [f"Right answers (%), by steps to the end{'':<4}{head}"]
    for name, passes in rows.items():
        for count, shares in zip(PASSES, passes, strict=True):
            cells = "".join(f"{100 * share:>4.0f}" for share in shares)
            lines.append(f"{name:<24}{count} pass{'es' if count > 1 else '  '}{'':<10}{cells}")
    return lines


def summary(result: dict) -> str:
    """One trail, then the loop's share of right answers for every distance."""
    trail, arrows = result["example"]["trail"], result["example"]["points to"]
    named = [trail[row[0]] if row[0] >= 0 else "a card of another trail" for row in arrows]
    return "\n".join(
        [
            "One trail:",
            "  " + " > ".join(trail),
            f"What {trail[0]} names after pass 1, 2, 3, 4: " + ", ".join(named[1:]),
            "",
            *table({name: result["right"][name] for name in (LOOP, FORGETS)}),
            "",
            f"Naming any end is right for {core.percent(result['lazy guess'])}",
        ]
    )


def details(result: dict) -> str:
    """The networks with three blocks, every seed's fourth pass, and where the loop looks."""
    lines = table({name: result["right"][name] for name in (UNTIED, SMALL)})
    lines += ["", "The fourth pass, cards 9 to 15 steps from their end, one number per seed (%)"]
    for name, shares in result["fourth pass, far cards"].items():
        lines.append(f"{name:<42}" + "".join(f"{100 * share:>4.0f}" for share in shares))
    looks = result["looks at the card it points to"]
    rows = "; ".join(" ".join(f"{100 * share:.0f}" for share in row) for row in looks)
    lines += ["", f"Attention (%) to the card it points to, pass 1 to 4, per seed: {rows}"]
    weights = ", ".join(f"{name} {count:,}" for name, count in result["weights"].items())
    return "\n".join([*lines, f"Weights: {weights}"])


def draw(result: dict) -> Figure:
    """Left: how far each pass gets. Right: the pass that was never trained, for every seed."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 3.8), layout="constrained", width_ratios=(1.45, 1)
    )
    rows = [
        f"{p} pass{'es' if p > 1 else ''}" + (" (as trained)" if p == 3 else "") for p in PASSES
    ]
    core.grid(left, result["right"][LOOP], rows, range(LONG))
    left.set_title(
        "One block in a loop: right answers (%)", loc="left", fontsize=11, color=core.INK
    )
    left.set_xlabel("Steps from the end of the trail", color=core.MUTED)
    core.style(right)
    for name, color in ((LOOP, core.BLUE), (UNTIED, core.ORANGE)):
        for shares in result["fourth pass, every seed"][name]:
            right.plot(range(LONG), shares, color=color, linewidth=1.6, alpha=0.55)
    right.axhline(result["lazy guess"], color=core.MUTED, linewidth=1.2, linestyle="--")
    right.text(0, result["lazy guess"] + 0.03, "naming any end", color=core.MUTED, fontsize=9.5)
    right.text(0, 0.8, "one block, used again", color=core.BLUE, fontsize=10)
    right.text(15, 0.05, "three blocks", color=core.ORANGE, fontsize=10, ha="right")
    right.set_title("After a fourth pass, every seed", loc="left", fontsize=11, color=core.INK)
    right.set_xlabel("Steps from the end of the trail", color=core.MUTED)
    right.set_xticks(range(0, LONG, 3))
    right.set_ylim(-0.03, 1.05)
    right.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    return core.titled(figure, "How far does each pass get?")


def draw_arrows(result: dict) -> Figure:
    """Where the cards of one trail point: at the start, and after each pass."""
    trail, arrows = result["example"]["trail"], result["example"]["points to"]
    figure, axes = plt.subplots(5, 1, figsize=(10, 5.2), sharex=True, layout="constrained")
    turn = torch.linspace(0, torch.pi, 40)
    for passes, (axis, row) in enumerate(zip(axes, arrows, strict=True)):
        for card, target in reversed(list(enumerate(row))):
            if target <= card:
                continue
            color, strong = (core.BLUE, True) if card == 0 else ("#b9c6d3", False)
            middle, half = (card + target) / 2, (target - card) / 2
            axis.plot(
                middle - half * torch.cos(turn),
                torch.sin(turn) * half**0.6,
                color=color,
                linewidth=2.4 if strong else 1,
            )
            axis.plot([target], [0], marker="v", color=color, markersize=7 if strong else 4)
        axis.plot(range(LONG), [0] * LONG, "o", color=core.INK, markersize=4)
        axis.set_ylim(-0.4, 3.6 if passes == 4 else 1.2 + 0.6 * passes)
        axis.axis("off")
        label = "start" if passes == 0 else f"pass {passes}"
        axis.text(-0.6, 0.6, label, ha="right", color=core.INK, fontsize=11)
    for card, name in enumerate(trail):
        axes[-1].text(card, -1.1, name, ha="center", va="top", color=core.MUTED, fontsize=9.5)
    axes[0].set_xlim(-2, LONG)
    return core.titled(figure, "Each card copies the arrow of the card it points to")


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"think": check_think, "by_steps": check_by_steps}[name](function)


def check_think(function: Callable) -> None:
    start = torch.arange(12.0).view(1, 3, 4)
    kept = start.clone()

    def block(state: Tensor) -> Tensor:
        return 2 * state + 1

    states = function(block, start, 3)
    assert_close(start, kept, msg="Your loop changed `start` itself.")
    assert isinstance(states, (list, tuple)), "Return a list with one state per pass."
    assert len(states) != 3, "Put the start, before any pass, first in the list."
    assert len(states) == 4, "Return the start and the state after each of the three passes."
    assert_close(states[0], start, msg="The first state in the list should be the start.")
    assert_close(states[1], 2 * start + 1, msg="The first pass applies the block to the start.")
    message = "Every pass should go on from the state that the last one left."
    assert_close(states[2], 4 * start + 3, msg=message)
    assert_close(states[3], 8 * start + 7, msg=message)
    assert len(function(block, start, 0)) == 1, "With no pass at all, only the start is left."
    again = function(block, start, 3, reset=True)
    assert len(again) == 4, "Return as many states with `reset` as without it."
    assert_close(again[0], start, msg="The first state should be the start, with `reset` too.")
    for state in again[1:]:
        assert_close(state, 2 * start + 1, msg="With `reset`, every pass begins from the start.")


def check_by_steps(function: Callable) -> None:
    said = torch.tensor([[7, 7, 7, 1, 1, 3], [2, 2, 5, 9, 9, 9]])
    end = torch.tensor([[7, 7, 7, 7, 7, 7], [2, 2, 2, 9, 9, 9]])
    steps = torch.tensor([[0, 0, 1, 3, 3, 3], [0, 1, 1, 0, 2, 3]])
    shares = function(said, end, steps)
    assert len(shares) == 4, "Return one share for every distance, here 0, 1, 2 and 3."
    shares = torch.tensor([float(share) for share in shares])

    def same(expected: list[float]) -> bool:
        return torch.allclose(shares, torch.tensor(expected), atol=1e-5)

    assert not same([4 / 12, 2 / 12, 1 / 12, 1 / 12]), (
        "Divide by the number of cards at that distance, not by the number of all cards."
    )
    assert not same([1, 6 / 7, 7 / 8, 8 / 12]), (
        "Count only the cards that are exactly that far from their end, not the nearer ones."
    )
    assert same([1, 2 / 3, 1, 1 / 4]), "Compare the names with the ends, one distance at a time."


BROKEN = '''
def one_trail_per_map():
    """Train and test a single pass, on maps with one trail of eight cards instead of four."""
    network = train(think, trails=1, passes=[1], maps=256, steps=600)
    cards = deal(256, 1, 8, torch.Generator().manual_seed(41))
    said = network.read(think(network.blocks[0], network.start(cards), 1)[-1]).argmax(-1)
    return [round(share, 2) for share in by_steps(said, cards.end, cards.steps)]
'''
BROKEN_RUN = "one_trail_per_map()"
QUICK = "seeds=[0]"


def the_mistake() -> dict:
    names = dict(globals())
    exec(BROKEN, names)  # noqa: S102
    return {"right after one pass": names["one_trail_per_map"]()}


@torch.no_grad()
def stale_cards(seeds: Iterable[int] = range(8)) -> dict:
    """The fourth pass once more, after every finished card is put back to how it arrived."""
    cards, rows = test_cards(), []
    for seed in seeds:
        loop = trained_loop(seed)
        states = think(loop.blocks[0], loop.start(cards), 3)
        fourth = loop.blocks[0](as_on_arrival(states, cards))
        rows.append(by_steps(loop.read(fourth).argmax(-1), cards.end, cards.steps))
    return {"fourth pass, every seed": rows}


def more_passes(seeds: Iterable[int] = range(3)) -> dict:
    """The changed input: draw 3 to 6 passes at random in training, then go far beyond."""
    near, long = test_cards(), deal(256, 2, 32, torch.Generator().manual_seed(41))
    rows = {"trails of 16, pass 6": [], "trails of 32, pass 5": [], "three passes, pass 5": []}
    for seed in seeds:
        longer, usual = train(think, passes=range(3, 7), seed=seed), trained_loop(seed)
        for name, loop, cards, passes in zip(
            rows, (longer, longer, usual), (near, long, long), (6, 5, 5), strict=True
        ):
            said = loop.read(think(loop.blocks[0], loop.start(cards), passes)[-1]).argmax(-1)
            rows[name].append(by_steps(said, cards.end, cards.steps))
    return {name: torch.tensor(shares).mean(0).tolist() for name, shares in rows.items()}


if __name__ == "__main__":
    also = {"break it": the_mistake, "stale cards": stale_cards, "try it": more_passes}
    core.command("W41", experiment, summary, details, draw, {"W41_arrows": draw_arrows}, also)
