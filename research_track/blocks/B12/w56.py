"""W56: does Qwen doubt its wrong totals, or only its hard bills?

We compare a wrong total with a right one twice: once from any two bills, and once from the same
bill with its lines in another order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from inspect import getsource

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, inside, qwen

PREDICTED = 0.8  # what we wrote down on 27 December 2026 at 09:27, before the first run
WORLDS = 20


def digit_doubts(logits: Tensor, tokens: Tensor) -> Tensor:
    """How much did Qwen doubt each token that it wrote?

    Row i of `logits` holds a score for every token in the vocabulary, just before Qwen wrote
    `tokens[i]`. Return minus the log of the probability it gave to each of these tokens.
    """
    logs = logits.log_softmax(-1)
    return -logs.gather(1, tokens[:, None])[:, 0]


DigitDoubts = Callable[[Tensor, Tensor], Tensor]


def same_bill(doubt: Tensor, wrong: Tensor, bill: Tensor) -> Tensor:
    """For each bill: how often does a wrong total have more doubt than a right one?

    Compare every wrong total of a bill with every right total of that same bill. The wrong one
    wins if it has more doubt, and a tie counts as half a win. Return the share of wins for each
    bill that has both kinds of totals. Leave the other bills out.
    """
    shares = []
    for one in bill.unique():
        mine, bad = doubt[bill == one], wrong[bill == one]
        if bad.any() and not bad.all():
            gap = mine[bad][:, None] - mine[~bad][None, :]
            shares.append((gap > 0).float().mean() + (gap == 0).float().mean() / 2)
    return torch.stack(shares) if shares else doubt.new_empty(0)


SameBill = Callable[[Tensor, Tensor, Tensor], Tensor]


def same_factor(sure: Tensor) -> Tensor:
    """Cut the chances of a bill's totals by the same factor, until they add up to 1 at most."""
    return sure / sure.sum().clamp(min=1)


def throw_again(sure: Tensor) -> Tensor:
    """Throw a die for each total of a bill, and start over while more than one comes out right."""
    odds = sure / (1 - sure)  # right against wrong
    return odds / (1 + odds.sum())  # the 1 stands for "none of them is right"


CutDown = Callable[[Tensor], Tensor]
WAYS = {"cut by the same factor": same_factor, "dice thrown again": throw_again}
copy_states = inside.copy_states  # the third function you write this week


def two_more() -> dict[str, Tensor]:
    """Two more numbers for each total at home that should be higher when it's wrong."""
    part = bills.stored()["home"]
    number = torch.tensor([row[2].isdigit() for row in part["rows"]])
    probe, asked = (torch.tensor(part[key])[number] for key in ("probe", "asked"))
    return {"a probe on its state": probe, "asking it": asked}


def by_lines(home: bills.Answers, value: Tensor) -> dict[str, float]:
    return {str(n): value[home.lines == n].mean().item() for n in (2, 3, 4)}


def experiment(same_bill: SameBill = same_bill) -> dict:
    """Score four ways to spot a wrong total, on any two bills and then on the same bill."""
    home, rows = bills.home(), {}
    others, lines = two_more(), home.lines.float()
    for name, score in {"Qwen's doubt": home.doubt, **others, "counting the lines": lines}.items():
        shares = same_bill(score, home.wrong, home.bill)
        rows[name] = {
            "any two bills": core.auroc(score, home.wrong),
            "same bill": shares.mean().item(),
            "interval": core.interval(shares),
        }
    return {
        "totals": len(home),
        "not a number": len(bills.stored()["home"]["rows"]) - len(home),
        "bills": len(home.bill.unique()),
        "bills with both": len(shares),
        "right by lines": by_lines(home, (~home.wrong).float()),
        "sure by lines": by_lines(home, torch.exp(-home.doubt)),
        "without two lines": core.auroc(home.doubt[home.lines > 2], home.wrong[home.lines > 2]),
        "prefers Yes to No": (others["asking it"] < 0).sum().item(),
        "scores": rows,
        "inside": inside.experiment(),
    }


def different_totals(home: bills.Answers) -> tuple[Tensor, Tensor]:
    """Which rows hold the same total of the same bill, and how sure Qwen was of it on average."""
    which = torch.stack([home.bill, home.said]).unique(dim=1, return_inverse=True)[1]
    count = which.bincount()
    return which, torch.zeros(len(count)).index_add(0, which, torch.exp(-home.doubt)) / count


def honest(
    ways: Mapping[str, CutDown] = WAYS, same_bill: SameBill = same_bill, worlds: int = WORLDS
) -> dict:
    """Simulate a Qwen whose doubts can be trusted. What would the two tests say about it?

    We keep the doubts and draw at most one right total for each bill. The surer Qwen was of a
    total, the better its chances. Together they can be above 100%, and `ways` cut them down.
    """
    home = bills.home()
    which, sure = different_totals(home)
    sure = sure.clamp(max=1 - 1e-6)
    owner = torch.zeros(len(sure), dtype=torch.long).index_put((which,), home.bill)
    totals = [(owner == one).nonzero()[:, 0] for one in owner.unique()]
    found = {}
    for name, cut_down in ways.items():
        chances = [cut_down(sure[some]) for some in totals]
        any_two, same = [], []
        for seed in range(worlds):
            dice = torch.rand(len(totals), generator=torch.Generator().manual_seed(seed))
            right = torch.zeros(len(sure), dtype=torch.bool)
            for some, chance, die in zip(totals, chances, dice, strict=True):
                right[some[(die < chance.cumsum(0)).nonzero()[:1, 0]]] = True
            wrong = ~right[which]
            any_two.append(core.auroc(home.doubt, wrong))
            same.append(same_bill(home.doubt, wrong, home.bill).mean().item())
        found[name] = [sum(any_two) / worlds, sum(same) / worlds]
    real = same_bill(home.doubt, home.wrong, home.bill).mean().item()
    return {
        "worlds": worlds,
        "ways": found,
        "the real Qwen": [core.auroc(home.doubt, home.wrong), real],
    }


def first_pair(home: bills.Answers) -> tuple[int, int]:
    """The first bill with three lines that Qwen adds up right in one order and wrong in another."""
    for one in home.bill[home.lines == 3].unique():
        rows = (home.bill == one).nonzero()[:, 0]
        right, wrong = rows[~home.wrong[rows]], rows[home.wrong[rows]]
        if len(right) and len(wrong):
            return right[0].item(), wrong[0].item()
    raise ValueError("Every bill is all right or all wrong.")


def ask_twice() -> str:
    """Let Qwen add up one bill now, in two orders. We don't say which total is right."""
    home, shown = bills.home(), []
    for row in first_pair(home):
        lines = home.asked[row]
        total, logs = qwen.reply([qwen.prompt(lines)])[0]
        shown.append(
            f"{qwen.written(lines)}\nTotal: {total}   ({100 * math.exp(sum(logs)):.0f}% sure)"
        )
    return "\n\n".join(shown)


def every_order(lines: qwen.Bill, digit_doubts: DigitDoubts = digit_doubts) -> str:
    """Let Qwen add up your own bill now, in up to six orders, and score each digit it writes."""
    right = sum(price for _, price in lines)
    turned = [[lines[i] for i in order] for order in bills.orders(lines)]
    prompts = [qwen.prompt(bill) for bill in turned]
    rows = [("The bill", "Total", "Doubt, token by token", "Together", "Sure", "")]
    # With two equal prices, only the names tell the orders apart.
    twice = len({price for _, price in lines}) < len(lines)
    for bill, prompt, (total, _) in zip(turned, prompts, qwen.reply(prompts), strict=True):
        each = digit_doubts(*qwen.scores(prompt, total)).tolist()
        rows.append(
            (
                " + ".join(f"{thing} {price}" if twice else f"{price}" for thing, price in bill),
                total,
                "  ".join(f"{doubt:.2f}" for doubt in each),
                f"{sum(each):.2f}",
                f"{100 * math.exp(-sum(each)):.0f}%",
                "right" if total == str(right) else f"wrong, it's {right}",
            )
        )
    first = max(14, *(len(row[0]) for row in rows))
    return core.table(rows, (first, 8, 28, 10, 7, 17))


def cell(value: float) -> str:
    return f"{100 * value:.0f}"


def summary(result: dict) -> str:
    """The scores out of 100. 50 is a coin flip, and a calculator gets 100."""
    rows = [("The wrong total is picked out", "any two bills", "same bill", "95% interval")]
    for name, row in result["scores"].items():
        low, high = row["interval"]
        cells = cell(row["any two bills"]), cell(row["same bill"]), f"{cell(low)} to {cell(high)}"
        rows.append((name, *cells))
    return f"{core.table(rows, (32, 15, 12, 15))}\n\n{counts(result)}"


def counts(result: dict) -> str:
    """What else is worth knowing about the totals at home."""
    right, sure = (
        ", ".join(f"{n} lines {cell(v)}%" for n, v in result[key].items())
        for key in ("right by lines", "sure by lines")
    )
    return (
        f"{result['totals']:,} totals for {result['bills']:,} bills. {result['not a number']} more "
        f"replies weren't a number.\n{result['bills with both']} bills have a right and a wrong "
        f"total.\nRight totals: {right}.\nQwen was this sure on average: {sure}.\n"
        f"Qwen scores Yes above No as the next token for {result['prefers Yes to No']:,} totals.\n"
        "Without the bills with two lines, its doubt gets "
        f"{cell(result['without two lines'])} on any two bills."
    )


def summary_honest(result: dict) -> str:
    """What the two tests would say if Qwen's doubts could be trusted."""
    rows = [("The wrong total is picked out", "any two bills", "same bill")]
    rows += [(f"Honest, {name}", *map(cell, found)) for name, found in result["ways"].items()]
    rows.append(("The real Qwen", *map(cell, result["the real Qwen"])))
    return (
        f"{core.table(rows, (44, 15, 12))}\n\n"
        f"The honest ones are averages over {result['worlds']} simulated worlds."
    )


def draw(result: dict) -> Figure:
    """How far each score falls when both totals come from the same bill."""
    figure, axis = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    for y, (name, row) in enumerate(result["scores"].items()):
        colour = core.BLUE if y == 0 else core.MUTED
        start, end = 100 * row["any two bills"], 100 * row["same bill"]
        arrow = {"arrowstyle": "-|>", "color": colour, "shrinkA": 6, "shrinkB": 6}
        axis.annotate("", (end, y), (start, y), arrowprops=arrow)
        axis.plot(start, y, "o", color="white", markeredgecolor=colour, markersize=9)
        axis.plot(end, y, "o", color=colour, markersize=9)
        near = {"facecolor": "white", "edgecolor": "none", "pad": 1}
        axis.text(start, y - 0.27, f"{start:.0f}", ha="center", color=core.MUTED, bbox=near)
        axis.text(end, y - 0.27, f"{end:.0f}", ha="center", fontweight="bold", bbox=near)
    axis.axvline(50, color=core.INK, linewidth=1.2, zorder=1)
    axis.text(50, 3.62, "a coin flip", ha="center", color=core.INK, bbox=near)
    mark = 100 * PREDICTED
    axis.plot([mark, mark], [-0.2, 0.2], color=core.ORANGE, linewidth=3)
    axis.text(mark, 0.45, "we predicted\nat least 80", ha="center", va="center", color=core.ORANGE)
    axis.set_yticks(range(len(result["scores"])), list(result["scores"]))
    axis.set_ylim(3.75, -0.6)
    axis.set_xlim(20, 100)
    axis.set_xlabel(
        "Wrong total picked out (% of pairs, averaged by bill for the full circles)",
        color=core.MUTED,
    )
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    axis.set_title(
        "Open circle: any two bills. Full circle: the same bill in two orders.",
        loc="left",
        color=core.MUTED,
        fontsize=11,
    )
    return core.titled(figure, "On the same bill, much less is left")


def check_doubts(function: DigitDoubts) -> None:
    logits = torch.tensor([[2, 2, 2, 2], [1, 7, 6, 2], [0, 0, 9, 0], [5, 4, 5, 5]]).float()
    tokens = torch.tensor([3, 2, 2, 0])
    found = torch.as_tensor(function(logits, tokens)).float()
    odds = logits.exp()
    share = odds[range(4), tokens] / odds.sum(1)
    assert found.shape == (4,), (
        f"Return one number for each of the 4 tokens. You returned the shape {tuple(found.shape)}."
    )
    assert not torch.allclose(found.abs(), logits[range(4), tokens]), (
        "These are Qwen's raw scores. Turn each row into probabilities first."
    )
    assert not torch.allclose(found, share, atol=1e-3), (
        "These are the probabilities. Doubt is minus their logarithm."
    )
    assert not torch.allclose(found, share.log(), atol=1e-3), (
        "These are the log-probabilities. Doubt is minus that, so it's never below 0."
    )
    assert not torch.allclose(found, -(odds.amax(1) / odds.sum(1)).log(), atol=1e-3), (
        "Pick the token that was written, also when another one was more likely."
    )
    down = odds / odds.sum(0)
    assert not torch.allclose(found, -down[range(4), tokens].log(), atol=1e-3), (
        "Every row has to add up to 1, not every column."
    )
    assert torch.allclose(found, -share.log(), atol=1e-3), (
        "In the first row all four tokens have the same score, so each has a probability of 25% "
        f"and a doubt of 1.39. You returned {found[0]:.2f}."
    )
    print("Your digit_doubts works.\n")


def check(function: SameBill) -> None:
    # Five bills with their rows mixed up. Three of them have a right and a wrong total.
    doubt = torch.tensor([3, 1, 2, 9, 9, 8, 1, 2.04, 5, 2, 2, 6, 0.1, 0.2, 4, 4])
    wrong = torch.tensor([1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1]).bool()
    bill = torch.tensor([4, 4, 4, 4, 0, 0, 2, 2, 2, 2, 2, 7, 9, 9, 7, 7])
    mixed = torch.randperm(len(doubt), generator=torch.Generator().manual_seed(0))
    doubt, wrong, bill = doubt[mixed], wrong[mixed], bill[mixed]
    before = doubt.clone()
    found = function(doubt, wrong, bill)
    assert torch.equal(doubt, before), "Your function changed the doubts it was given."
    found = torch.as_tensor(found).float()
    assert found.ndim == 1 and len(found) > 1, "Return one share per bill, not one for all bills."
    assert len(found) != 11, "You returned one number for each pair. Average them for every bill."
    assert len(found) == 3 and not found.isnan().any(), (
        f"Three of these five bills have a right and a wrong total. You returned {len(found)} "
        "shares. Leave out bills where all totals are right or all are wrong."
    )
    got = [round(x, 3) for x in sorted(found.tolist())]
    assert got != [0.5, 0.667, 0.667], "Two equal doubts say nothing. Count a tie as half a win."
    assert got != [0, 0.667, 0.667], "Two equal doubts are half a win, not a loss."
    assert got != [0.333, 0.333, 0.75], (
        "This is how often the right total has more doubt. Ask it about the wrong one."
    )
    assert got == [0.25, 0.667, 0.667], (
        "Compare every wrong total of a bill with every right one of that bill. These three bills "
        f"give 0.25, 0.667 and 0.667. You returned {got}."
    )
    twice = function(
        torch.tensor([0.0, 1, 0, 2]), torch.arange(4) == 1, torch.zeros(4, dtype=torch.long)
    )
    assert abs(float(twice) - 2 / 3) < 1e-6, (
        "Two orders of a bill can have the same doubt, and each of them counts. Here the wrong "
        f"total beats two of three right ones. You returned {float(twice):.2f}."
    )
    print("Your same_bill works.\n")


CELLS = {
    "ask": """
print(w56.ask_twice())
""",
    "own-bill": """
w56.check_doubts(digit_doubts)

mine = [("tray", 21), ("toaster", 9), ("stool", 33)]  # type a bill of your own

print(w56.every_order(mine, digit_doubts))
""",
    "test": """
w56.check(same_bill)

# Qwen's doubt about a total is what your digit_doubts gives for its tokens, added up.
doubt = -torch.tensor([sum(logs) for logs in home.logs])
scores = {"Qwen's doubt": doubt, **w56.two_more(), "counting the lines": home.lines.float()}
one_pile = torch.zeros_like(home.bill)  # pretend that all totals belong to one bill

table = [("The wrong total is picked out", "any two bills", "same bill", "95% interval")]
for (name, score), mark in zip(scores.items(), "osd^", strict=True):
    any_two = 100 * same_bill(score, home.wrong, one_pile).mean()
    shares = 100 * same_bill(score, home.wrong, home.bill)  # one number per bill
    low, high = core.interval(shares)
    table.append((name, f"{any_two:.0f}", f"{shares.mean():.0f}", f"{low:.0f} to {high:.0f}"))
    plt.plot(["any two bills", "the same bill"], [any_two, shares.mean()], f"{mark}-", label=name)

plt.axhline(50, color="black", linestyle=":")  # a coin flip
plt.ylabel("wrong total picked out (% of pairs)")
plt.title("On the right, each bill counts once")
plt.legend()
plt.show()
print(core.table(table, (32, 15, 12, 15)))
print()
print(w56.counts(core.saved("W56")))
""",
    "honest": f"""
{getsource(same_factor)}

{getsource(throw_again)}

# Each of them gets how sure Qwen was of the different totals of one bill. If it wrote a total in
# several orders, that's the average. Add a way of your own, if you like.
ways = {{"cut by the same factor": same_factor, "dice thrown again": throw_again}}

print(w56.summary_honest(w56.honest(ways, same_bill)))
""",
    "broken": """
def broken_same_bill(doubt, wrong, bill):
    shares = []
    for one in bill.unique():
        mine, bad = doubt[bill == one], wrong[bill == one]
        if bad.any() and not bad.all():
            # "The wrong total has at least as much doubt as the right one."
            shares.append((mine[bad][:, None] >= mine[~bad][None, :]).float().mean())
    return torch.stack(shares)


print(w56.summary(w56.experiment(broken_same_bill)))
""",
    "yours": """
# Another way to spot a wrong total. Higher should mean "more likely wrong".
mine = home.last  # the doubt about the last digit alone. Also try home.first.

print("any two bills", round(100 * core.auroc(mine, home.wrong)))
print("same bill    ", round(100 * same_bill(mine, home.wrong, home.bill).mean().item()))
""",
    "map": """
inside.check(copy_states)

right = [("frame", 11), ("mirror", 56), ("ladder", 82)]  # Qwen writes 149
wrong = [("mirror", 56), ("frame", 11), ("ladder", 82)]  # Qwen writes 200

# Only after every second block, to save time. This takes about a minute, or two on a busy computer.
found = inside.one_by_one(copy_states, right, wrong, blocks=range(2, 25, 2))
inside.draw_map(found)
plt.show()
""",
    "inside": """
print(inside.summary(inside.experiment()))
""",
}


if __name__ == "__main__":
    core.command(
        "W56",
        experiment,
        summary,
        draw,
        {"inside": lambda result: inside.draw(result["inside"])},
        ask=ask_twice,
        honest=lambda: summary_honest(honest()),
        inside=lambda: inside.summary(inside.experiment()),
    )
