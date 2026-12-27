"""Look inside Qwen for W56: copy states from one order of a bill into another.

We compare an order that Qwen gets right with one that it gets wrong, and look at the first digit
of the total. Copy some states from the right order into the wrong one. Does the right digit come
back? The two prompts have to line up token by token, or a state would land in the wrong place.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, qwen

BLOCKS = 24
LINES = "the first line", "the second line", "the third line"
BILL, BETWEEN, LAST = "the whole bill", "everything in between", "the last position"
# The same copies from other bills. For one of them Qwen writes the wrong digit first, for the other
# the right one.
WRONG_BILL, WRONG_LAST = (
    "whole bill, from a bill with the wrong digit",
    "last position, from a bill with the wrong digit",
)
RIGHT_LAST = "last position, from a bill with the right digit"
SHOWN = (1, 6, 12, 14, 15, 16, 17, 18, 20, 24)
SEEN = {"\n": "↵", " ": "␣"}  # how the map shows a line break and a space
# The bill that the week starts with. Qwen writes 149 for the first order and 200 for the second.
RIGHT = [("frame", 11), ("mirror", 56), ("ladder", 82)]
WRONG = [("mirror", 56), ("frame", 11), ("ladder", 82)]


def copy_states(source: Tensor, where: Tensor) -> qwen.Hook:
    """Make a hook that copies states from another run into this one.

    PyTorch calls a hook when a block has finished, with (block, inputs, states). Whatever the hook
    returns takes the place of `states`. Here these are the states of several copies of one run,
    as [copy, position, width].

    `source` has the states of the other run after the same block, as [position, width].
    `where` is [copy, position], and true where a state should be replaced.
    """

    def hook(block, inputs, states):
        return torch.where(where[:, :, None], source, states)

    return hook


CopyStates = Callable[[Tensor, Tensor], qwen.Hook]


class Doubled(torch.nn.Module):
    """A pretend block. What comes out isn't what went in."""

    def forward(self, inputs: Tensor) -> Tensor:
        return 2 * inputs


def check(function: CopyStates) -> None:
    # Three copies of a run with four positions.
    inputs = torch.arange(1.0, 25).view(4, 6).repeat(3, 1, 1)
    source = -torch.arange(1.0, 25).view(4, 6)
    where = torch.tensor([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 1]]).bool()

    def run(where: Tensor) -> Tensor:
        kept, hook = source.clone(), function(source, where)
        assert callable(hook), "Return the hook itself: a function that PyTorch can call later."
        block = Doubled()
        block.register_forward_hook(hook)
        found, copies = block(inputs[: len(where)].clone()), len(where)
        assert isinstance(found, Tensor) and found.shape == (copies, 4, 6), (
            "Your hook should return all the states, as [copy, position, width], with the marked "
            f"ones replaced. With {copies} {'copy' if copies == 1 else 'copies'} it returned "
            f"{list(found.shape) if isinstance(found, Tensor) else type(found).__name__}."
        )
        assert torch.equal(source, kept), "Your hook changed `source`. It should only read from it."
        return found

    found, states, marked = run(where), 2 * inputs, where[:, :, None]
    assert not torch.equal(found, states), (
        "Nothing changed. Your hook has to return the new states."
    )
    assert not torch.equal(found, torch.where(marked, source, inputs)), (
        "Where nothing is copied, you returned what went into the block. Keep `states`, which came "
        "out of it."
    )
    assert not torch.equal(found, torch.where(marked, states, source)), (
        "You replaced the states that aren't marked, and kept the marked ones."
    )
    assert not torch.equal(found, source.expand_as(found)), (
        "You replaced every state. Only replace those that `where` marks."
    )
    assert torch.equal(found, torch.where(marked, source, states)), (
        "In the first copy, only position 0 should change, and it should become `source[0]`. In "
        "the third copy, positions 1 and 3 become `source[1]` and `source[3]`."
    )
    assert torch.equal(run(where[2:]), found[2:]), "It should work with a single copy, too."
    assert torch.equal(run(torch.zeros_like(where)), states), (
        "If `where` marks nothing, every state should stay as it was."
    )
    print("Your copy_states works.\n")


def roles(tokens: Tensor) -> dict[str, Tensor]:
    """Which positions belong to each line of the bill, to the last position, and to the rest."""
    tokenizer, _ = qwen.load()
    place = torch.arange(len(tokens), device=tokens.device)
    over = (tokens == tokenizer.convert_tokens_to_ids(qwen.END)).nonzero()[0, 0]
    bill, last = place < over, place == len(tokens) - 1
    breaks = (tokens == tokenizer.convert_tokens_to_ids("Ċ")) & bill
    lines_to_go = breaks.flip(0).cumsum(0).flip(0)  # a line break belongs to the line it ends
    lines = {name: bill & (lines_to_go == 2 - i) for i, name in enumerate(LINES)}
    return lines | {BILL: bill, BETWEEN: ~bill & ~last, LAST: last}


def first_digits(copy_states: CopyStates, prompts: Sequence[str]) -> dict[str, str]:
    """Copy whole groups of states after each block. Which first digit does Qwen write then?

    The prompts are the wrong order of a bill, its right order, and two other bills. We copy from
    each of the others into the first. Each result has one digit per block.
    """
    tokenizer, _ = qwen.load()
    (into, *_), (_, right, *others), shared = qwen.states(prompts)
    places = roles(into)
    copies = {name: (right, places[name]) for name in (*LINES, BILL, BETWEEN, LAST)} | {
        WRONG_BILL: (others[0], places[BILL]),
        WRONG_LAST: (others[0], places[LAST]),
        RIGHT_LAST: (others[1], places[LAST]),
    }
    found = dict.fromkeys(copies, "")
    for block in range(1, BLOCKS + 1):
        hooks = [copy_states(run[block - 1], where[None]) for run, where in copies.values()]

        def each_its_own(module, inputs, states, hooks=hooks):
            rows = states.split(1)
            return torch.cat([hook(module, inputs, row) for hook, row in zip(hooks, rows)])

        best = qwen.with_hook(into, shared, block, each_its_own, len(copies)).argmax(-1)
        for name, token in zip(copies, best.tolist(), strict=True):
            said = tokenizer.decode([token])
            found[name] += said if said in set("0123456789") else "?"
    return found


def one_by_one(
    copy_states: CopyStates,
    right: qwen.Bill,
    wrong: qwen.Bill,
    blocks: Sequence[int] = range(1, BLOCKS + 1),
) -> dict:
    """Copy a single state from the right order into the wrong one, for each block and token.

    How likely is the first digit of the right total then?
    """
    tokenizer, _ = qwen.load()
    prompts = [qwen.prompt(bill) for bill in (wrong, right)]
    digit = str(sum(price for _, price in right))[0]
    (into, _), (own, source), shared = qwen.states(prompts)
    one_each = torch.eye(len(into), dtype=torch.bool, device=into.device)
    token = tokenizer.convert_tokens_to_ids(digit)

    def chance(states: Tensor, where: Tensor, block: int) -> list[float]:
        hook = copy_states(states[block - 1], where)
        return qwen.with_hook(into, shared, block, hook, len(where))[:, token].tolist()

    nothing, all_of_them = torch.zeros_like(one_each[:1]), torch.ones_like(one_each[:1])
    found = []
    for block in blocks:
        found.append(chance(source, one_each, block))
        print(f"\rcopied after block {block} of {BLOCKS}", end="", flush=True)
    print()
    return {
        "digit": digit,
        "tokens": [SEEN.get(text := tokenizer.decode([i]), text) for i in into.tolist()],
        "wrong order": chance(own, nothing, BLOCKS)[0],
        "right order": chance(source, all_of_them, BLOCKS)[0],
        "blocks": list(blocks),
        "chance": found,
    }


def drawing_both(back: Tensor, bill: Tensor, other: Tensor, draws: int = 20_000) -> list[float]:
    """A 95% interval that also draws the bills we copy from, since some of them serve several pairs.

    A pair counts as often as both of its bills came up. Each bill we copy into still counts once.
    """
    rng = torch.Generator().manual_seed(0)

    def times_drawn(which: Tensor) -> Tensor:
        names, which = which.unique(return_inverse=True)
        picks = torch.randint(len(names), (draws, len(names)), generator=rng)
        times = torch.zeros(draws, len(names)).scatter_add_(1, picks, torch.ones(picks.shape))
        return times[:, which]

    pairs_of_bill = (bill[:, None] == bill).sum(1)
    weight = times_drawn(bill) * times_drawn(other) / pairs_of_bill
    shares = (weight * back).sum(1) / weight.sum(1)
    return shares.quantile(torch.tensor([0.025, 0.975])).tolist()


def experiment() -> dict:
    """For all pairs in our file: how often does the right first digit come back after a copy?"""
    kept, rows = bills.stored()["inside"], bills.stored()["home"]["rows"]
    pairs = kept["pairs"]
    bill = torch.tensor([rows[wrong][0] for wrong, *_ in pairs])
    other = torch.tensor([rows[pair[2]][0] for pair in pairs])
    shares: dict[str, list[list[float]]] = {}
    control = {}
    for column, name in enumerate(kept["copied"], start=4):
        back = [[digit == rows[pair[1]][2][0] for digit in pair[column]] for pair in pairs]
        back = torch.tensor(back).float()
        # Some bills have several pairs, and each bill counts once.
        by_bill = torch.stack([back[bill == one].mean(0) for one in bill.unique()], 1)
        shares[name] = [[each.mean().item(), *core.interval(each)] for each in by_bill]
        if name == WRONG_LAST:
            block = int(by_bill.mean(1).argmax())
            interval = drawing_both(back[:, block], bill, other)
            control = {"block": block + 1, "share": [shares[name][block][0], *interval]}
            moved = [
                sum(pair[column][b] != rows[pair[0]][2][0] for pair in pairs) for b in range(24)
            ]
            control |= {"changed": max(moved), "changed at": moved.index(max(moved)) + 1}
    wrong, right, _, _, *digits = pairs[0]
    return {
        "pairs": len(pairs),
        "bills": len(bill.unique()),
        "first pair": {
            "wrong": rows[wrong][2],
            "right": rows[right][2],
            "digits": dict(zip(kept["copied"], digits, strict=True)),
        },
        "shares": shares,
        "control": control,
        "map": kept["map"],
    }


def summary(result: dict) -> str:
    """One pair block by block, and all pairs together."""
    first = result["first pair"]
    lines = [f"{name:<48}{digits}" for name, digits in first["digits"].items()]
    rows, widest = [("After block", *map(str, SHOWN))], 0.0
    for name, shares in result["shares"].items():
        rows.append((name, *(f"{100 * shares[block - 1][0]:.0f}" for block in SHOWN)))
        widest = max(widest, *(max(high - share, share - low) for share, low, high in shares))
    control = result["control"]
    share, low, high = control["share"]
    return (
        f"Our first bill: {first['wrong']} is wrong, {first['right']} is right. Copy states from the "
        "right order into the wrong one,\nafter block 1, after block 2, ... and after block 24. "
        "Which first digit does Qwen write each time?\n\n" + "\n".join(lines) + "\n\n"
        f"{result['pairs']} pairs from {result['bills']} bills. How often does the right first digit "
        "come back? In percent, as an average over bills:\n\n"
        f"{core.table(rows, (48, *[5] * len(SHOWN)))}\n\n"
        f"The 95% intervals over bills reach at most {100 * widest:.0f} points to either side.\n"
        "Some of the bills we copy from serve several pairs. Draw those at random too, and the "
        f"{100 * share:.0f} after block {control['block']}\n(last position, from a bill with the "
        f"wrong digit) could be anything from {100 * low:.0f} to {100 * high:.0f}.\n"
        f"After block {control['changed at']}, that copy changes the first digit in "
        f"{control['changed']} of the {result['pairs']} pairs, to the right one or to another."
    )


COLOURS = {BILL: core.ORANGE, BETWEEN: core.MUTED, LAST: core.AQUA}


def show_map(axis, found: dict) -> None:
    """One field for each block and token: the chance of the right first digit after that copy."""
    before, tokens, blocks = found["wrong order"], found["tokens"], found["blocks"]
    half = (blocks[-1] - blocks[0]) / (len(blocks) - 1) / 2  # half the height of a field
    top = blocks[-1] + half
    shades = LinearSegmentedColormap.from_list("", [core.MUTED, "white", core.BLUE])
    image = axis.imshow(
        torch.tensor(found["chance"]),
        cmap=shades,
        norm=TwoSlopeNorm(before, 0, 1),
        aspect="auto",
        origin="lower",
        extent=(-0.5, len(tokens) - 0.5, blocks[0] - half, top),
    )
    bar = axis.figure.colorbar(image, ax=axis, pad=0.02, ticks=(0, before, 1), aspect=30)
    bar.ax.set_yticklabels(["0%", f"{100 * before:.0f}%", "100%"], color=core.MUTED)
    bar.ax.tick_params(length=0)
    bar.outline.set_visible(False)
    axis.set_xticks(range(len(tokens)), tokens, rotation=90)
    over, last = tokens.index(qwen.END), len(tokens) - 1
    groups = (
        ("the bill", COLOURS[BILL], 0, over),
        ("in between", COLOURS[BETWEEN], over, last),
        ("last", COLOURS[LAST], last, last + 1),
    )
    for name, colour, first, end in groups:
        for label in axis.get_xticklabels()[first:end]:
            label.set_color(colour)
        middle = (first + end - 1) / 2
        axis.text(middle, top + 0.4, name, color=colour, ha="center", fontweight="bold")
        if first:
            axis.axvline(first - 0.5, color="white", linewidth=3)
    axis.set_yticks([block for block in (1, 4, 8, 12, 16, 20, 24) if block in blocks])
    axis.set_ylabel("Copied after this block", color=core.MUTED)
    title = f"One state at a time: how likely is a {found['digit']}?"
    axis.set_title(title, loc="left", color=core.MUTED, fontsize=11, pad=20)
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)


def draw_map(found: dict) -> Figure:
    figure, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    show_map(axis, found)
    return figure


def draw(result: dict) -> Figure:
    """The first pair, one state at a time, next to all pairs with whole groups of states."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.4, 5.2), width_ratios=(3, 2), sharey=True, layout="constrained"
    )
    show_map(left, result["map"])
    blocks = range(1, BLOCKS + 1)
    lines = {
        BILL: ("-", core.ORANGE, (90, 8, "copy the\nwhole bill", "right")),
        LAST: ("-", core.AQUA, (92, 21, "copy the\nlast position", "right")),
        BETWEEN: ("-", core.MUTED, (12, 21, "copy everything\nin between", "left")),
        WRONG_BILL: ("--", core.ORANGE, None),
        WRONG_LAST: ("--", core.AQUA, None),
    }
    for name, (dashes, colour, label) in lines.items():
        middle, low, high = (100 * torch.tensor(result["shares"][name])).T
        right.plot(middle, blocks, dashes, color=colour, linewidth=2)
        if dashes == "-":
            right.fill_betweenx(blocks, low, high, color=colour, alpha=0.15, linewidth=0)
        if label:
            x, y, text, side = label
            right.text(x, y, text, color=colour, ha=side, va="center", fontweight="bold")
    dashed = "dashed: copy from a bill\nwith the wrong digit"
    right.text(24, 12.5, dashed, color=core.INK, va="center", fontweight="bold")
    right.set_xlim(-2, 102)
    label = "The right first digit comes back (%, average over bills)"
    right.set_xlabel(label, color=core.MUTED)
    title = f"Many states at a time, for {result['pairs']} pairs"
    right.set_title(title, loc="left", color=core.MUTED, fontsize=11, pad=20)
    core.style(right, grid="both")
    right.tick_params(labelleft=True)
    text = "Copying the bill works up to block 14, copying the last position from block 17 on"
    return core.titled(figure, text)
