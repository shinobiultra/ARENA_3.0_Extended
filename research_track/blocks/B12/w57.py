"""W57: a person can check 20 of every 100 bills. Which ones should it be?

Two alarms can catch equally many wrong totals and still leave very different amounts of money on
the table. So we count the euros, at the same number of checks for every alarm.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core

CHECKS = tuple(range(0, 101, 5))  # out of every 100 bills
BUDGET = 20
PRICES = (2, 5, 10, 20, 30, 50)  # euros for checking one bill by hand
DRAWS = 1000
DOUBT, LINES, BEST = "Qwen's doubt", "the longest bills", "the best possible"
LARGEST = "the largest totals"
FIRST, LAST = "doubt about the first digit", "doubt about the last digit"
SIZES = {"below 10": (1, 9), "10 to 99": (10, 99), "100 or more": (100, 10**9)}


def euros_lost(doubt: Tensor, off: Tensor, checks: int) -> tuple[float, float]:
    """Check the most doubtful bills by hand and let the others go out.

    `off` says by how many euros each total is wrong, and `checks` how many bills you can check.
    A checked bill is put right. Return the share of the wrong totals that you caught, and the
    euros that are still lost per bill, counted over all bills.
    """
    checked = doubt.argsort(descending=True, stable=True)[:checks]
    lost = off.clone()
    lost[checked] = 0
    caught = (off[checked] > 0).sum() / (off > 0).sum()
    return caught.item(), lost.mean().item()


EurosLost = Callable[[Tensor, Tensor, int], tuple[float, float]]


def alarms(answers: bills.Answers) -> dict[str, Tensor]:
    """Ways to put the bills in a queue. The highest score is checked first.

    The best possible queue knows by how much each total is off. No real alarm does.
    """
    return {
        DOUBT: answers.doubt,
        LINES: answers.lines.float(),
        LARGEST: answers.said.float(),
        FIRST: answers.first,
        LAST: answers.last,
        BEST: answers.off,
    }


def streams(home: bills.Answers, each: int = 400, turns: int = 6) -> list[Tensor]:
    """Six queues of customers with `each` bills of every length, one order per bill.

    The queues take turns with the orders, so every order of a bill is used equally often. The
    customers arrive in a random sequence, which also settles ties between equal scores.
    """
    first = {n: home.bill[home.lines == n].unique()[:each] for n in home.lines.unique().tolist()}
    rows = [(home.bill == one).nonzero()[:, 0] for one in torch.cat(list(first.values()))]
    mixed = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))
    return [
        torch.stack([rows[i][(i + turn) % len(rows[i])] for i in mixed.tolist()])
        for turn in range(turns)
    ]


def measure(euros_lost: EurosLost, queues: list[tuple[dict, Tensor]], share: int) -> dict:
    """The average over the queues, for each alarm: caught, F1 and euros lost."""
    found: dict[str, list[float]] = {}
    for scores, off in queues:
        checks, wrong = round(share * len(off) / 100), (off > 0).sum().item()
        for name, score in scores.items():
            caught, lost = euros_lost(score, off, checks)
            f1 = 2 * caught * wrong / max(checks + wrong, 1)
            total = found.setdefault(name, [0.0, 0.0, 0.0])
            for i, value in enumerate((caught, f1, lost)):
                total[i] += value / len(queues)
    return {n: dict(zip(("caught", "F1", "lost"), v, strict=True)) for n, v in found.items()}


def experiment(euros_lost: EurosLost = euros_lost, draws: int = DRAWS) -> dict:
    """Give every alarm the same number of checks, then count what each one misses."""
    home = bills.home()
    picks = streams(home)
    parts = [home.take(rows) for rows in picks]
    queues = [(alarms(part), part.off) for part in parts]
    curves = {share: measure(euros_lost, queues, share) for share in CHECKS}
    at_budget = curves[BUDGET]
    everyone = torch.cat([part.off for part in parts])
    result = {
        "bills": len(picks[0]),
        "wrong": (everyone > 0).float().mean().item(),
        "check nothing": everyone.mean().item(),
        "checks": list(CHECKS),
        "alarms": {
            name: {
                key: [curves[share][name][key] for share in CHECKS] for key in ("caught", "lost")
            }
            for name in at_budget
        },
        f"at {BUDGET}": at_budget,
    }
    if draws:
        result["pays"] = {name: pays(row["lost"], everyone) for name, row in at_budget.items()}
        result["prices"] = by_price(euros_lost)
        result["differences"] = differences(euros_lost, queues, draws)
        result["by size"] = by_size(parts)
        result["examples"] = examples(parts[0])
    return result


def pays(lost: float, off: Tensor) -> list[float]:
    """The prices of a check between which 20 checks beat checking everything and nothing."""
    share = BUDGET / 100
    return [lost / (1 - share), (off.mean().item() - lost) / share]


def differences(euros_lost: EurosLost, queues: list, draws: int) -> dict:
    """Four comparisons at the same number of checks, with intervals over bills."""
    generator = torch.Generator().manual_seed(0)
    count = len(queues[0][1])
    kept: dict[str, dict[str, list[float]]] = {}
    pairs = {
        "longest bills minus doubt": (LINES, DOUBT),
        "largest totals minus longest bills": (LARGEST, LINES),
        "largest totals minus doubt": (LARGEST, DOUBT),
        "last digit minus first digit": (LAST, FIRST),
    }
    for draw in range(draws + 1):
        rows = torch.randint(count, (count,), generator=generator) if draw else torch.arange(count)
        again = [({n: s[rows] for n, s in scores.items()}, off[rows]) for scores, off in queues]
        found = measure(euros_lost, again, BUDGET)
        for label, (a, b) in pairs.items():
            for key in ("caught", "lost"):
                gap = found[a][key] - found[b][key]
                kept.setdefault(label, {}).setdefault(key, []).append(gap)
    quantiles = torch.tensor([0.025, 0.975])
    return {
        label: {
            key: {"mean": gaps[0], "interval": torch.tensor(gaps[1:]).quantile(quantiles).tolist()}
            for key, gaps in row.items()
        }
        for label, row in kept.items()
    }


def by_price(euros_lost: EurosLost = euros_lost, prices: Sequence[float] = PRICES) -> dict:
    """What does each alarm cost per bill, if checking one bill by hand costs this many euros?

    For each price we pick the cheapest number of checks on the practice bills. Then we count what
    that number costs on the bills at home: the checks, plus the mistakes that still go out.
    """
    known, home = bills.practice(), bills.home()
    parts = [home.take(rows) for rows in streams(home)]
    trial, real = (
        {share: measure(euros_lost, queues, share) for share in CHECKS}
        for queues in ([(alarms(known), known.off)], [(alarms(part), part.off) for part in parts])
    )
    found: dict[str, dict[str, list]] = {}
    for name in trial[0]:
        chosen = [
            min(CHECKS, key=lambda share: trial[share][name]["lost"] + price * share / 100)
            for price in prices
        ]
        euros = [
            real[share][name]["lost"] + price * share / 100
            for share, price in zip(chosen, prices, strict=True)
        ]
        found[name] = {"checks": chosen, "euros": euros}
    found["check nothing"] = {"euros": [real[0][DOUBT]["lost"]] * len(prices)}
    found["check everything"] = {"euros": list(prices)}
    return {"prices": list(prices), "alarms": found}


def summary_price(result: dict) -> str:
    """The cheapest way to run each alarm, in euros per bill, for each price of a check."""
    found, widths = result["alarms"], (30, *[7] * len(result["prices"]))
    names = (DOUBT, LINES, LARGEST, BEST, "check nothing", "check everything")
    rows = [("One check costs (euros)", *(f"{price:g}" for price in result["prices"]))]
    rows += [(name, *(f"{cost:.1f}" for cost in found[name]["euros"])) for name in names]
    checks = [("Checks per 100 bills", *[""] * len(result["prices"]))]
    checks += [(name, *map(str, found[name]["checks"])) for name in names[:3]]
    return f"{core.table(rows, widths)}\n\n{core.table(checks, widths)}"


def by_size(parts: list[bills.Answers]) -> dict:
    """How many mistakes are small, large or huge, and how many of them each alarm finds."""
    found = {}
    for size, (low, high) in SIZES.items():
        row = {"of the mistakes": 0.0, "of the euros": 0.0}
        for part in parts:
            inside = (part.off >= low) & (part.off <= high)
            row["of the mistakes"] += (inside.sum() / part.wrong.sum()).item() / len(parts)
            row["of the euros"] += (part.off[inside].sum() / part.off.sum()).item() / len(parts)
            for name, score in alarms(part).items():
                rung = score.argsort(descending=True, stable=True)[: BUDGET * len(part) // 100]
                share = (inside[rung].sum() / inside.sum()).item()
                row[name] = row.get(name, 0.0) + share / len(parts)
        found[size] = row
    return found


def examples(part: bills.Answers) -> list[str]:
    """The most expensive mistake on a bill with three lines, and a cheap one."""
    three = part.lines == 3
    large = torch.where(three, part.off, 0).argmax().item()
    small = torch.where(three & (part.off == 1), part.doubt, 0).argmax().item()
    return [part.show(large), part.show(small)]


def summary(result: dict) -> str:
    """What each alarm catches and misses at the same number of checks."""
    rows = [(f"{BUDGET} checks per 100 bills", "wrong totals caught", "F1", "euros lost per bill")]
    for name, row in result[f"at {BUDGET}"].items():
        rows.append((name, f"{100 * row['caught']:.0f}%", f"{row['F1']:.2f}", f"{row['lost']:.1f}"))
    rows.append(
        ("at random", f"{BUDGET}%", "", f"{result['check nothing'] * (1 - BUDGET / 100):.1f}")
    )
    head = (
        f"{result['bills']:,} bills, {100 * result['wrong']:.0f}% of the totals are wrong. "
        f"If nobody checks, {result['check nothing']:.1f} euros are lost per bill.\n"
    )
    lines = [head, core.table(rows, (30, 21, 7, 21))]
    if "differences" in result:
        lines.append("")
        for label, row in result["differences"].items():
            caught, lost = row["caught"], row["lost"]
            (a, b), (c, d) = caught["interval"], lost["interval"]
            lines.append(
                f"{label}: caught {100 * caught['mean']:+.0f} points ({100 * a:+.0f} to "
                f"{100 * b:+.0f}), lost {lost['mean']:+.1f} euros ({c:+.1f} to {d:+.1f})"
            )
        names = list(result[f"at {BUDGET}"])
        short = ("doubt", "longest", "largest", "first", "last", "best")
        head = ("off by", "of mistakes", "of euros", *short)
        rows = [head]
        for size, row in result["by size"].items():
            cells = [row["of the mistakes"], row["of the euros"], *(row[name] for name in names)]
            rows.append((size, *(f"{100 * value:.0f}%" for value in cells)))
        lines += ["", core.table(rows, (14, 12, 10, *[9] * len(short)))]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The same alarms twice: by the mistakes they catch, and by the money they save."""
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    checks, nothing = result["checks"], result["check nothing"]
    colours = {DOUBT: core.BLUE, LINES: core.ORANGE, LARGEST: core.AQUA, BEST: core.MUTED}
    for axis, key, scale in zip(axes, ("caught", "lost"), (100, 1), strict=True):
        random = [share if key == "caught" else nothing * (1 - share / 100) for share in checks]
        axis.plot(checks, random, ":", color=core.MUTED, linewidth=1.5)
        for name, colour in colours.items():
            values = [scale * value for value in result["alarms"][name][key]]
            width = 1.2 if name == BEST else 2.4
            axis.plot(checks, values, color=colour, linewidth=width, label=name)
        axis.axvline(BUDGET, color=core.GRID, linewidth=1.5, zorder=0)
        axis.set_xlabel("Bills checked by hand (of every 100)", color=core.MUTED)
        core.style(axis, "y")
        axis.set_xlim(0, 100)
    axes[0].set_title("Wrong totals caught (%)", loc="left", color=core.INK, fontsize=11)
    axes[1].set_title("Euros still lost per bill", loc="left", color=core.INK, fontsize=11)
    axes[0].set_ylim(0, 103)
    axes[1].set_ylim(0, None)
    axes[0].text(72, 62, "at random", color=core.MUTED)
    axes[1].legend(frameon=False, labelcolor="linecolor", fontsize=11, loc="upper right")
    return core.titled(figure, "Two alarms, the same number of checks")


def check(function: EurosLost) -> None:
    doubt = torch.tensor([0.1, 3.0, 0.5, 2.0, 0.2])
    off = torch.tensor([0.0, 1.0, 100.0, 10.0, 0.0])
    before = doubt.clone(), off.clone()
    found = function(doubt, off, 2)
    assert torch.equal(doubt, before[0]) and torch.equal(off, before[1]), (
        "Your function changed the tensors it was given. Work on a copy."
    )
    assert isinstance(found, (tuple, list)) and len(found) == 2, (
        "Return two numbers: the share of wrong totals caught, and the euros lost per bill."
    )
    caught, lost = (float(value) for value in found)
    assert caught > 0, "You checked the least doubtful bills. Start with the most doubtful one."
    assert caught < 1, (
        "This is the share of your checks that found a mistake. Divide by the number of wrong "
        "totals instead."
    )
    assert abs(caught - 2 / 3) < 1e-6, (
        f"Two checks find 2 of the 3 wrong totals here. You returned {caught:.2f}."
    )
    assert abs(lost - 100 / 3) > 1e-3, "Divide by all five bills, also by the ones you checked."
    assert abs(lost - 20) < 1e-5, (
        f"One bill of the five goes out with 100 euros too much, which is 20 euros per bill. "
        f"You returned {lost:.1f}."
    )
    assert function(doubt, off, 0)[1] > 22, "Without any checks, all the mistakes go out."
    assert function(doubt, off, 5)[1] == 0, "With five checks, nothing should be lost."


def yours(euros_lost: EurosLost, alarm: Callable[[bills.Answers], Tensor]) -> str:
    """Your own alarm next to Qwen's doubt: try it on the practice bills, then look at home."""
    home = bills.home()
    groups = {"practice bills": [bills.practice()], "at home": map(home.take, streams(home))}
    rows = [(f"With {BUDGET} checks", *groups)], [("yours",), (DOUBT,)]
    for parts in groups.values():
        queues = [({"yours": alarm(part).float(), DOUBT: part.doubt}, part.off) for part in parts]
        found = measure(euros_lost, queues, BUDGET)
        for i, row in enumerate(found.values()):
            rows[1][i] += (f"{100 * row['caught']:.0f}% caught, {row['lost']:.1f} euros lost",)
    return core.table(rows[0] + rows[1], (18, 30, 30))


CELLS = {
    "look": """
example = home.take(home.off >= 100).show(0), home.take(home.off == 1).show(0)
print(*example, sep="\\n\\n")
""",
    "test": """
w57.check(euros_lost)
show(w57, w57.experiment(euros_lost))
""",
    "price": """
PRICES = (2, 5, 10, 20, 30, 50)  # euros for checking one bill by hand

print(w57.summary_price(w57.by_price(euros_lost, PRICES)))
""",
    "broken": """
def broken_euros_lost(doubt, off, checks):
    # Ring for every total that is less likely than a coin flip. (-log(0.5) is 0.69.)
    rings = doubt > 0.69
    caught = (off[rings] > 0).sum() / (off > 0).sum()
    return caught.item(), torch.where(rings, 0, off).mean().item()


show(w57, w57.experiment(broken_euros_lost, draws=0))
""",
    "yours": """
def my_alarm(part):
    # part.doubt, part.first, part.last, part.lines, part.said, or anything you make of them
    return part.doubt * part.said


print(w57.yours(euros_lost, my_alarm))
""",
}


if __name__ == "__main__":
    core.command(
        "W57",
        experiment,
        summary,
        draw,
        prices=lambda: summary_price(by_price()),
    )
