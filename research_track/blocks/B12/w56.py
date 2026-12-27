"""W56: does Qwen doubt its wrong totals, or only its hard bills?

We compare a wrong total with a right one twice: once from any two bills, and once from the same
bill with its lines in another order.
"""

from __future__ import annotations

import math
from collections.abc import Callable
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
    return torch.stack(shares)


SameBill = Callable[[Tensor, Tensor, Tensor], Tensor]


def honest_world(sure: Tensor, seed: int) -> Tensor:
    """Throw the dice once for each answer. If Qwen was 70% sure, it's wrong three times in ten."""
    dice = torch.rand(len(sure), generator=torch.Generator().manual_seed(seed))
    return dice > sure


HonestWorld = Callable[[Tensor, int], Tensor]
copy_states = inside.copy_states  # the third function you write this week


def scores(home: bills.Answers) -> dict[str, Tensor]:
    """Four numbers that should be higher when a total is wrong."""
    part = bills.stored()["home"]
    number = torch.tensor([row[2].isdigit() for row in part["rows"]])
    probe, asked = (torch.tensor(part[key])[number] for key in ("probe", "asked"))
    return {
        "Qwen's doubt": home.doubt,
        "a probe on its state": probe,
        "asking it": asked,
        "counting the lines": home.lines.float(),
    }


def by_lines(home: bills.Answers, value: Tensor) -> dict[str, float]:
    return {str(n): value[home.lines == n].mean().item() for n in (2, 3, 4)}


def experiment(same_bill: SameBill = same_bill) -> dict:
    """Score four ways to spot a wrong total, on any two bills and then on the same bill."""
    home, rows = bills.home(), {}
    found = scores(home)
    for name, score in found.items():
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
        "says it is right": (found["asking it"] < 0).sum().item(),
        "scores": rows,
        "inside": inside.experiment(),
    }


def different_totals(home: bills.Answers) -> tuple[Tensor, Tensor]:
    """Which rows hold the same total of the same bill, and how sure Qwen was of it on average."""
    which = torch.stack([home.bill, home.said]).unique(dim=1, return_inverse=True)[1]
    count = which.bincount()
    return which, torch.zeros(len(count)).index_add(0, which, torch.exp(-home.doubt)) / count


def honest(
    same_bill: SameBill = same_bill, honest_world: HonestWorld = honest_world, worlds: int = WORLDS
) -> dict:
    """What would the two tests say about a Qwen whose probabilities can be trusted?

    Each answer gets a throw of its own. A total can't be right in one order and wrong in another,
    so we also try worlds where equal totals of a bill share one throw.
    """
    home = bills.home()
    which, sure = different_totals(home)
    drawn = [honest_world(torch.exp(-home.doubt), seed) for seed in range(worlds)]
    shared = [honest_world(sure, seed)[which] for seed in range(worlds)]
    same, one_throw = (
        [same_bill(home.doubt, wrong, home.bill).mean().item() for wrong in some]
        for some in (drawn, shared)
    )
    return {
        "worlds": worlds,
        "any two bills": sum(core.auroc(home.doubt, wrong) for wrong in drawn) / worlds,
        "same bill": sum(same) / worlds,
        "lowest": min(same),
        "highest": max(same),
        "one throw for equal totals": sum(one_throw) / worlds,
        "the real Qwen": [
            core.auroc(home.doubt, home.wrong),
            same_bill(home.doubt, home.wrong, home.bill).mean().item(),
        ],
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
    right, sure = (
        ", ".join(f"{n} lines {cell(v)}%" for n, v in result[key].items())
        for key in ("right by lines", "sure by lines")
    )
    return (
        f"{core.table(rows, (32, 15, 12, 15))}\n\n"
        f"{result['totals']:,} totals for {result['bills']:,} bills. {result['not a number']} more "
        f"replies weren't a number.\n{result['bills with both']} bills have a right and a wrong "
        f"total.\nRight totals: {right}. Qwen was this sure on average: {sure}.\n"
        f"Asked whether its total is right, it says Yes to {result['says it is right']:,} of them.\n"
        "Without the bills with two lines, its doubt gets "
        f"{cell(result['without two lines'])} on any two bills."
    )


def summary_honest(result: dict) -> str:
    """What the two tests would say if Qwen's probabilities could be trusted."""
    spread = f"from {cell(result['lowest'])} to {cell(result['highest'])}"
    honest = cell(result["any two bills"]), cell(result["same bill"]), spread
    rows = [
        ("The wrong total is picked out", "any two bills", "same bill", ""),
        (f"An honest Qwen, in {result['worlds']} worlds", *honest),
        ("The real Qwen", *map(cell, result["the real Qwen"]), ""),
    ]
    return (
        f"{core.table(rows, (32, 15, 12, 16))}\n\n"
        "If equal totals of a bill share one throw, the honest Qwen gets "
        f"{cell(result['one throw for equal totals'])} on the same bill."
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
    axis.set_xlabel("The wrong total is picked out (% of pairs)", color=core.MUTED)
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
    twice = function(torch.tensor([0.0, 1, 0, 2]), torch.arange(4) == 1, torch.zeros(4))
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
show(w56, w56.experiment(same_bill))
""",
    "honest": f"""
{getsource(honest_world)}

print(w56.summary_honest(w56.honest(same_bill, honest_world)))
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

# Only after every second block, to save time. This takes about a minute.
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
