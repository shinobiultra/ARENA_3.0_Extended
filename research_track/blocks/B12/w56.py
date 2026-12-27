"""W56: does Qwen doubt its wrong totals, or only its hard bills?

We compare a wrong total with a right one twice: once from any two bills, and once from the same
bill with its lines in another order.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, qwen

PREDICTED = 0.8  # what we wrote down on 27 December 2026 at 09:27, before the first run
WORLDS = 20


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


def honest_world(doubt: Tensor, seed: int) -> Tensor:
    """Roll the dice: which totals are wrong, if Qwen's probabilities are exactly right?

    A total that Qwen gives a probability of 70% is wrong three times out of ten. Doubt is minus
    the log of that probability. Return a boolean for each total, True if it is wrong.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(len(doubt), generator=generator) > torch.exp(-doubt)


HonestWorld = Callable[[Tensor, int], Tensor]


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
    for name, score in scores(home).items():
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
        "scores": rows,
        "honest": honest(same_bill),
    }


def different_totals(home: bills.Answers) -> list[tuple[list[Tensor], Tensor]]:
    """For each bill: the rows of each different total, and how sure Qwen was of it on average."""
    sure, found = torch.exp(-home.doubt), []
    for one in home.bill.unique():
        rows = (home.bill == one).nonzero()[:, 0]
        said = home.said[rows]
        groups = [rows[said == total] for total in said.unique()]
        found.append((groups, torch.stack([sure[group].mean() for group in groups])))
    return found


def one_right_total(home: bills.Answers, seed: int) -> Tensor:
    """The same dice, for a world in which a bill can't have two different right totals.

    Each different total of a bill gets one die. All dice of a bill are thrown again until at most
    one total is right. We draw from the odds, which gives the same result without the waiting.
    """
    generator = torch.Generator().manual_seed(seed)
    wrong = torch.ones(len(home), dtype=torch.bool)
    for groups, sure in different_totals(home):
        sure = sure.clamp(max=1 - 1e-6)
        odds = torch.cat([torch.ones(1), sure / (1 - sure)])  # the first is "none of them"
        drawn = torch.multinomial(odds, 1, generator=generator).item()
        if drawn:
            wrong[groups[drawn - 1]] = False
    return wrong


def honest(
    same_bill: SameBill = same_bill, honest_world: HonestWorld = honest_world, worlds: int = WORLDS
) -> dict:
    """What would the two tests say about a Qwen whose probabilities are exactly right?"""
    home = bills.home()

    def score(drawn: list[Tensor]) -> dict:
        same = [same_bill(home.doubt, wrong, home.bill).mean().item() for wrong in drawn]
        return {
            "any two bills": sum(core.auroc(home.doubt, wrong) for wrong in drawn) / len(drawn),
            "same bill": sum(same) / len(same),
            "lowest": min(same),
            "highest": max(same),
        }

    seeds = range(worlds)
    sums = [sure.sum().item() for _, sure in different_totals(home) if len(sure) > 1]
    return {
        "worlds": worlds,
        "bills with different totals": len(sums),
        "more than 100% sure": sum(total > 1 for total in sums),
        "your dice": score([honest_world(home.doubt, seed) for seed in seeds]),
        "one right total": score([one_right_total(home, seed) for seed in seeds]),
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


def every_order(lines: qwen.Bill) -> str:
    """Let Qwen add up your own bill now, in up to six orders."""
    right = sum(price for _, price in lines)
    turned = [[lines[i] for i in order] for order in bills.orders(lines)]
    shown = []
    for bill, (total, logs) in zip(turned, qwen.reply(list(map(qwen.prompt, turned))), strict=True):
        prices = " + ".join(str(price) for _, price in bill)
        verdict = "right" if total == str(right) else f"wrong, it is {right}"
        sure = 100 * math.exp(sum(logs))
        shown.append(f"{prices} = {total:<5}{sure:3.0f}% sure, {verdict}")
    return "\n".join(shown)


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
        f"total.\nRight totals: {right}. Qwen was this sure on average: {sure}."
    )


def summary_honest(result: dict) -> str:
    """What the two tests would say if Qwen's probabilities were exactly right."""
    rows = [
        (f"An honest Qwen, {result['worlds']} worlds", "any two bills", "same bill", "from ... to")
    ]
    names = {"your dice": "your dice", "one right total": "... one right total per bill"}
    for key, label in names.items():
        row = result[key]
        spread = f"{cell(row['lowest'])} to {cell(row['highest'])}"
        rows.append((label, cell(row["any two bills"]), cell(row["same bill"]), spread))
    return (
        f"{core.table(rows, (32, 15, 12, 15))}\n\n"
        f"For {result['bills with different totals']} bills, the real Qwen wrote more than one "
        "total. Add up how sure it was of each:\n"
        f"that's more than 100% for {result['more than 100% sure']} of them."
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
    return core.titled(figure, "On the same bill, most of the signal is gone")


def check(function: SameBill) -> None:
    doubt = torch.tensor([3.0, 1.0, 2.0, 9.0, 9.0, 1.0, 2.0, 2.0, 5.0, 6.0, 0.1, 0.2])
    wrong = torch.tensor([1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1]).bool()
    bill = torch.tensor([4, 4, 4, 0, 0, 2, 2, 2, 7, 7, 9, 9])
    before = doubt.clone()
    found = function(doubt, wrong, bill)
    assert torch.equal(doubt, before), "Your function changed the doubts it was given."
    found = torch.as_tensor(found).float()
    assert found.ndim == 1 and len(found) > 1, "Return one share per bill, not one for all bills."
    assert len(found) == 3 and not found.isnan().any(), (
        f"Three of these five bills have a right and a wrong total. You returned {len(found)} "
        "shares. Leave out bills where all totals are right or all are wrong."
    )
    got = [round(x, 3) for x in sorted(found.tolist())]
    assert got != [0, 0.5, 1], "Two equal doubts say nothing. Count a tie as half a win."
    assert got != [0, 0, 1], "Two equal doubts are half a win, not a loss."
    assert got != [0, 0.75, 1], (
        "This is how often the right total has more doubt. Ask it about the wrong one."
    )
    assert got == [0, 0.25, 1], f"These three bills give 0, 0.25 and 1. You returned {got}."


def check_honest(function: HonestWorld) -> None:
    doubt = torch.tensor([0.0, 50.0, 0.3567]).repeat(3000, 1)
    found = torch.as_tensor(function(doubt.flatten(), 0))
    assert found.shape == (9000,), "Return one value for each total."
    assert found.dtype == torch.bool, "Return booleans: True if the total is wrong."
    sure, lost, seventy = found.reshape(3000, 3).float().mean(0).tolist()
    assert not (sure > 0.9 and lost < 0.1), "This marks the right totals. Mark the wrong ones."
    assert sure == 0, "A total with no doubt has a probability of 1, so it's never wrong."
    assert lost > 0.99, "A total with a doubt of 50 is next to impossible, so it's always wrong."
    assert abs(seventy - 0.3) < 0.05, (
        "A doubt of 0.357 is a probability of 70%, so about 30% of these totals should be wrong. "
        f"You marked {100 * seventy:.0f}%."
    )
    again, other = (torch.as_tensor(function(doubt.flatten(), seed)) for seed in (0, 1))
    assert torch.equal(found, again), "The same seed should give the same world."
    assert not torch.equal(found, other), "Another seed should give another world."


CELLS = {
    "ask": """
print(w56.ask_twice())
""",
    "own-bill": """
mine = [("lamp", 34), ("chair", 57), ("rug", 28)]  # type a bill of your own

print(w56.every_order(mine))
""",
    "test": """
w56.check(same_bill)
show(w56, w56.experiment(same_bill))
""",
    "honest": """
w56.check_honest(honest_world)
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


show(w56, w56.experiment(broken_same_bill))
""",
    "yours": """
# Another way to spot a wrong total. Higher should mean "more likely wrong".
mine = home.last  # the doubt about the last digit alone. Also try home.first.

print("any two bills", round(100 * core.auroc(mine, home.wrong)))
print("same bill    ", round(100 * same_bill(mine, home.wrong, home.bill).mean().item()))
""",
}


if __name__ == "__main__":
    core.command(
        "W56", experiment, summary, draw, ask=ask_twice, honest=lambda: summary_honest(honest())
    )
