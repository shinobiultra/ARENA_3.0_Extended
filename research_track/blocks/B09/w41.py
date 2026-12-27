"""W41: how far does a loop get with each pass?

One transformer block, applied several times, has to find the end of every card's trail. We train
it with three passes, then stop it earlier or let it run on, on trails twice as long. After that we
change a single card between two passes and see which other cards notice.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial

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
RIVALS = {UNTIED: 64, SMALL: 36}  # how wide they are
TRAINED = {}  # the networks of this session, and the loop that each one was trained with


def think(block: Callable, start: Tensor, passes: int, reset: bool = False) -> list[Tensor]:
    """Apply the same block `passes` times. Return the start and the state after every pass.

    `start` is [map, card, width], and `block` turns such a state into the next one. With
    `reset`, every pass begins from the start again, so that nothing is carried over.
    """
    states = [start]
    for _ in range(passes):
        states.append(block(start if reset else states[-1]))
    return states


def who_notices(
    block: Callable, read: Callable, state: Tensor, twin: Tensor, card: Tensor, passes: int
) -> list[Tensor]:
    """Change one card of every map, run on, and find the cards that now give another answer.

    `state` and `twin` are two sets of states, [map, card, width]. `card` is [map], the place of one
    card in each map. Give this card its state from `twin` and leave the others as they are. Then
    run the block `passes` times, with the change and without it. `read` turns states into one
    name per card, [map, card].

    Return `passes + 1` tables [map, card], the first one for right after the change. True means
    that the card gives another name than it does without the change.
    """
    maps = torch.arange(len(state))
    changed = state.clone()
    changed[maps, card] = twin[maps, card]
    runs = think(block, state, passes), think(block, changed, passes)
    return [read(old) != read(new) for old, new in zip(*runs, strict=True)]


def by_steps(said: Tensor, end: Tensor, steps: Tensor) -> list[float]:
    """The share of right answers at each distance: 0, 1, 2, ... steps from the end.

    All three inputs are [map, card]: the name that the network says for a card, the name of its
    trail's end, and how many steps away that end is.
    """
    right = said == end
    return [right[steps == k].float().mean().item() for k in range(int(steps.max()) + 1)]


def lazy_guess(cards: Cards) -> Tensor:
    """Follow no arrow at all: answer every card with the first one that points to itself."""
    first_end = (cards.name == cards.points_to).int().argmax(1, keepdim=True)
    return cards.name.gather(1, first_end).expand_as(cards.name)


def trained(name: str = LOOP, seed: int = 0, own: Think | None = None) -> Network:
    """The loop or one of its rivals after training with three passes. Each is trained once.

    With `own`, the loop is trained with your function, and again if you change that function.
    """
    network, used = TRAINED.get((name, seed), (None, None))
    if network is None or own not in (None, used):
        shape = {"blocks": 3, "width": RIVALS[name]} if name in RIVALS else {}
        network = train(own or think, seed=seed, **shape)
        TRAINED[name, seed] = network, own
    return network


def test_cards(length: int = LONG, maps: int = 256) -> Cards:
    return deal(maps, 4, length, torch.Generator().manual_seed(41))


def shares_right(network: Network, states: list[Tensor], cards: Cards) -> list[list[float]]:
    """One row per pass, from the first."""
    said = [names(network, state) for state in states]
    return [by_steps(said[passes], cards.end, cards.steps) for passes in PASSES]


def names(network: Network, state: Tensor) -> Tensor:
    """The network's answer for every card."""
    return network.read(state).argmax(-1)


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
    think: Think = think, seeds: Iterable[int] = range(8), rivals: Iterable[str] = RIVALS
) -> dict:
    """Train the loop and its rivals with three passes, then run each for one to six."""
    cards, seeds, rivals = test_cards(), list(seeds), list(rivals)
    runs = {name: [] for name in (LOOP, FORGETS, *rivals)}
    onward = {name: [] for name in rivals}
    looks = []
    for seed in seeds:
        loop = trained(LOOP, seed, think)
        start, block = loop.start(cards), loop.blocks[0]
        states = think(block, start, max(PASSES))
        runs[LOOP].append(shares_right(loop, states, cards))
        looks.append(looks_ahead(loop, cards, states))
        states = think(block, start, max(PASSES), reset=True)
        runs[FORGETS].append(shares_right(loop, states, cards))
        for name in rivals:
            rival = trained(name, seed)
            start, blocks = rival.start(cards), list(rival.blocks)
            states = one_block_per_pass(blocks)(None, start, max(PASSES))
            runs[name].append(shares_right(rival, states, cards))
            # The other way to go on: use the last block again and again
            states = one_block_per_pass([*blocks, *[blocks[-1]] * 3])(None, start, max(PASSES))
            onward[name].append(shares_right(rival, states, cards))
    fourth = {name: [far_share(run[3]) for run in rows] for name, rows in runs.items()}
    for name, rows in onward.items():
        fourth[f"{name}, repeating the last"] = [far_share(run[3]) for run in rows]
    return {
        "seeds": seeds,
        "weights": {
            LOOP: sum(p.numel() for p in Network().blocks.parameters()),
            **{
                x: sum(p.numel() for p in Network(3, RIVALS[x]).blocks.parameters()) for x in rivals
            },
        },
        "right": {name: torch.tensor(rows).mean(0).tolist() for name, rows in runs.items()},
        "fourth pass, every seed": {
            LOOP: [run[3] for run in runs[LOOP]],
            UNTIED: [run[3] for run in runs[UNTIED]],
        },
        "fourth pass, far cards": fourth,
        "looks at the card it points to": looks,
        "lazy guess": (lazy_guess(cards) == cards.end).float().mean().item(),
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
    """The loop's share of right answers for every distance."""
    return "\n".join(
        [
            *table({name: result["right"][name] for name in (LOOP, FORGETS)}),
            "",
            f"Naming any end is right for {core.percent(result['lazy guess'])}",
        ]
    )


def details(result: dict) -> str:
    """The networks with three blocks, every seed's fourth pass, and where the loop looks."""
    lines = table({name: result["right"][name] for name in RIVALS if name in result["right"]})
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


# One card changes


@torch.no_grad()
def one_card(who_notices: Callable = who_notices, seeds: Iterable[int] = range(8)) -> dict:
    """After pass 1, one card gets an arrow to another trail. Whose answers change?

    In every map it's the second-last card of a trail, so that fourteen cards lie behind it.
    """
    cards = deal(256, 4, LONG, torch.Generator().manual_seed(44))
    maps, place = torch.arange(256), places(cards)
    ones = (cards.steps == 1).nonzero()[:, 1].view(256, 4)
    card = ones[:, 0]
    behind = torch.where(cards.end == cards.end[maps, card][:, None], cards.steps - 1, -1)
    # The new arrow leads to a card of another trail, eleven steps from its end
    far = (cards.steps == 11) & (cards.end == cards.end[maps, ones[:, 1]][:, None])
    arrows = cards.points_to.clone()
    arrows[maps, card] = cards.name[far]
    changed = replace(cards, points_to=arrows)
    counts, shares, shown = [], [], None
    for seed in seeds:
        loop = trained(LOOP, seed)
        state, twin = (think(loop.blocks[0], loop.start(x), 1)[-1] for x in (cards, changed))
        read = partial(names, loop)
        tables = who_notices(loop.blocks[0], read, state, twin, card, 3)
        counts.append([table.sum(1).float().mean().item() for table in tables])
        shares.append(
            [
                [table[behind == k].float().mean().item() for k in range(LONG - 1)]
                for table in tables
            ]
        )
        first = tables[2][0].nonzero()[:, 0]
        first = first[behind[0, first].argsort()]
        shown = shown or [NAMES[k] for k in cards.name[0, first].tolist()]
    order = place[0][walk(cards, LONG - 1)[0, int((behind[0] == LONG - 2).nonzero())]]
    return {
        "cards that change their answer, after pass 1 to 4": counts,
        "share of maps, by steps behind the changed card": torch.tensor(shares).mean(0).tolist(),
        "example": {
            "trail": [NAMES[k] for k in cards.name[0, order].tolist()],
            "changed": NAMES[int(cards.name[0, card[0]])],
            "notice by pass 3": shown,
        },
    }


def noticed(result: dict) -> str:
    """How many cards give another answer, and which ones."""
    shown = result["example"]
    counts = torch.tensor(result["cards that change their answer, after pass 1 to 4"])
    lines = [
        "One trail:",
        "  " + " > ".join(shown["trail"]),
        f"We change {shown['changed']} after pass 1. After pass 3, these cards have another answer: "
        + ", ".join(shown["notice by pass 3"]),
        "",
        f"{'Cards that change their answer, of 64':<44}" + "".join(f"{p:>8}" for p in range(1, 5)),
    ]
    for name, row in (("mean", counts.mean(0)), ("lowest network", counts.amin(0))):
        lines.append(f"{f'  after pass, {name}':<44}" + "".join(f"{x:>8.2f}" for x in row.tolist()))
    return "\n".join(lines)


def draw_noticed(result: dict) -> Figure:
    """Which cards of the trail notice the change, after each pass."""
    figure, axis = plt.subplots(figsize=(9, 2.6), layout="constrained")
    shares = result["share of maps, by steps behind the changed card"]
    core.grid(axis, shares, ["pass 1", "pass 2", "pass 3", "pass 4"], range(LONG - 1))
    axis.set_xlabel("Steps behind the card that we changed after pass 1", color=core.MUTED)
    return core.titled(figure, "Whose answer changes? (% of maps)")


SECOND = core.Study("one card", one_card, noticed, draw_noticed)


# The checks


def check(function: Callable) -> None:
    name = function.__name__.removeprefix("broken_")
    {"think": check_think, "who_notices": check_who_notices}[name](function)
    print(f"All tests for `{name}` passed!")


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
    calls = []
    function(lambda state: calls.append(state) or block(state), start, 5, reset=True)
    assert len(calls) == 5, "With `reset`, run the block in every pass too: the same work."
    leaf = start.clone().requires_grad_()
    last = function(block, leaf, 3)[-1]
    assert last.requires_grad, "Training needs the gradient. Don't detach or copy the data."
    last.sum().backward()
    message = "The gradient should run back through all the passes."
    assert leaf.grad is not None and torch.allclose(leaf.grad, torch.tensor(8.0)), message


def check_who_notices(function: Callable) -> None:
    """A block in which every card copies the next one, so a change travels from card to card."""

    def block(state: Tensor) -> Tensor:
        return state.roll(-1, 1)

    def read(state: Tensor) -> Tensor:
        return state[..., 0].round().long()  # the name doesn't depend on the second number

    state = torch.arange(36.0).view(3, 6, 2)
    twin, card = 100 - state, torch.tensor([4, 1, 3])
    twin[2, :, 0] = state[2, :, 0]  # in the last map, no card changes its name
    kept = state.clone(), twin.clone()
    tables = function(block, read, state, twin, card, 2)
    same = torch.equal(state, kept[0]) and torch.equal(twin, kept[1])
    assert same, "Your function changed `state` or `twin` itself. Work on a copy."
    assert len(tables) == 3, "Return one table for right after the change and one for each pass."
    assert all(table.shape == (3, 6) and table.dtype == torch.bool for table in tables), (
        "Each table is [map, card] and holds True or False."
    )
    first = [table[:2].nonzero().tolist() for table in tables]
    assert first[0] == [[0, 4], [1, 1]], "Change one card in each map, the one that `card` names."
    message = (
        "Change the card once, at the start. Then run both on, and compare them after the same"
        " number of passes."
    )
    assert first[1] == [[0, 3], [1, 0]] and first[2] == [[0, 2], [1, 5]], message
    assert not any(table[2].any() for table in tables), (
        "Compare the names that `read` gives. A state can change while its name stays the same."
    )
    # In the last map only the second coordinate changes. Now let it decide the name.
    other = function(block, lambda x: x[..., 1].long(), state, twin, card, 2)
    assert [row[2].nonzero().flatten().tolist() for row in other] == [[3], [2], [1]], (
        "Copy the whole state of the chosen card. Here `read` uses the second coordinate."
    )


BROKEN = '''
def one_trail_per_map():
    """Train and test a single pass, on maps with one trail of eight cards instead of four."""
    network = train(think, trails=1, passes=[1], maps=256, steps=600)
    cards = deal(256, 1, 8, torch.Generator().manual_seed(41))
    said = network.read(think(network.blocks[0], network.start(cards), 1)[-1]).argmax(-1)
    return [round(share, 2) for share in w41.by_steps(said, cards.end, cards.steps)]
'''
BROKEN_RUN = "one_trail_per_map()"
# The notebook's first cell of this week: the main table, with nothing hidden
OPEN = '''
# Trains your loop with three passes, for about 40 seconds
loop = w41.trained("one block in a loop", own=think)
cards = w41.test_cards()  # 256 new maps with trails of 16
for reset in (False, True):
    states = think(loop.blocks[0], loop.start(cards), passes=6, reset=reset)
    print("\\nWith `reset`, so every pass starts over" if reset else "Your loop, right answers in %")
    print("steps to the end", *(f"{steps:3}" for steps in range(16)))
    for passes, state in enumerate(states[1:], start=1):
        right = loop.read(state).argmax(-1) == cards.end  # [map, card]
        shares = [right[cards.steps == steps].float().mean() for steps in range(16)]
        print(f"after pass {passes}    ", *(f"{100 * share:3.0f}" for share in shares))
guess = (w41.lazy_guess(cards) == cards.end).float().mean()
print(f"\\nNaming any end is right for {100 * guess:.0f}%")

# A rival with three separate blocks, for about 40 seconds more, and the figure
w41_result = w41.experiment(think=think, seeds=[0], rivals=["three blocks"])
w41.draw(w41_result);
# details(w41, w41_result) prints the controls and the smaller tables
'''.strip()


def the_mistake() -> dict:
    scope = dict(globals()) | {"w41": sys.modules[__name__]}
    exec(BROKEN, scope)  # noqa: S102
    return {"right after one pass": scope["one_trail_per_map"]()}


@torch.no_grad()
def stale_cards(seeds: Iterable[int] = range(8)) -> dict:
    """The fourth pass once more, after we put finished cards back to how they arrived.

    First restore all of them. Then try each target distance from 9 to 15 separately. In the
    result, "only the card they copy from" means one source 8 steps ahead per trail. We restore
    all four together in each map. For distances 13 to 15 those sources are already at arrival.
    """
    cards, every, single = test_cards(), [], []
    place, path = places(cards), walk(cards, 8)
    for seed in seeds:
        loop = trained(LOOP, seed)
        states = think(loop.blocks[0], loop.start(cards), 3)
        fresh, shares = as_on_arrival(states, cards), []
        every.append(by_steps(names(loop, loop.blocks[0](fresh)), cards.end, cards.steps))
        for steps in range(9, LONG):
            maps, card = (cards.steps == steps).nonzero(as_tuple=True)
            source, mixed = place[maps, path[maps, card, 8]], states[-1].clone()
            mixed[maps, source] = fresh[maps, source]
            said = names(loop, loop.blocks[0](mixed))
            shares.append(by_steps(said, cards.end, cards.steps)[steps])
        single.append(shares)
    return {"fourth pass, every seed": every, "only the card they copy from, 9 to 15 steps": single}


@torch.no_grad()
def more_passes(seeds: Iterable[int] = range(3)) -> dict:
    """Draw 3 to 6 passes in training, using more block calls. Then test on trails of 32."""
    near, long = test_cards(), deal(256, 2, 32, torch.Generator().manual_seed(41))
    beyond, passes = long.steps > 16, range(5, 11)
    # Each map has two ends. The one that isn't mine shows how often a loop just names an end
    is_end = long.name == long.points_to
    ends = long.name[is_end].view(256, 2)
    other = torch.where(long.end == ends[:, :1], ends[:, 1:], ends[:, :1])
    result = {"trails of 16, six passes": [], "passes on trails of 32": list(passes)}
    for name in ("usual training", "three to six passes"):
        result[name] = {"beyond 16 steps, right": [], "beyond 16 steps, the other end": []}
    for seed in seeds:
        longer = train(think, passes=range(3, 7), seed=seed)
        said = longer.read(think(longer.blocks[0], longer.start(near), 6)[-1]).argmax(-1)
        result["trails of 16, six passes"].append(by_steps(said, near.end, near.steps))
        for name, loop in (
            ("usual training", trained(LOOP, seed)),
            ("three to six passes", longer),
        ):
            states = think(loop.blocks[0], loop.start(long), max(passes))
            said = [loop.read(states[count]).argmax(-1)[beyond] for count in passes]
            for row, truth in zip(result[name].values(), (long.end, other), strict=True):
                row.append([(x == truth[beyond]).float().mean().item() for x in said])
    return result


if __name__ == "__main__":
    also = {"break it": the_mistake, "stale cards": stale_cards, "try it": more_passes}
    core.command("W41", experiment, summary, details, draw, SECOND, also)
