"""W57: a person can check 20 of every 100 bills. Which ones should it be?

Two alarms can catch equally many wrong totals and still leave very different amounts of money on
the table. So we count the euros, at the same number of checks for every alarm.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core

CHECKS = tuple(range(0, 101, 5))  # out of every 100 bills
BUDGET = 20
DRAWS = 1000
DOUBT, LINES, BEST = "Qwen's doubt", "counting the lines", "the best possible"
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
            name: {key: [curves[share][name][key] for share in CHECKS] for key in ("caught", "lost")}
            for name in at_budget
        },
        f"at {BUDGET}": at_budget,
    }
    if draws:
        result["differences"] = differences(euros_lost, queues, draws)
        result["by size"] = by_size(parts)
        result["examples"] = examples(parts[0])
    return result


def differences(euros_lost: EurosLost, queues: list, draws: int) -> dict:
    """Two comparisons at the same number of checks, with intervals over bills."""
    generator = torch.Generator().manual_seed(0)
    count = len(queues[0][1])
    kept: dict[str, dict[str, list[float]]] = {}
    pairs = {"lines minus doubt": (LINES, DOUBT), "last minus first": (LAST, FIRST)}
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


def at_price(euros_lost: EurosLost, price: float) -> dict:
    """What does each alarm cost per bill, if checking one bill by hand costs `price` euros?

    We pick each alarm's number of checks on the practice bills, where it costs least, and then
    count what it costs on the bills at home. All costs are in euros per bill.
    """
    known, home = bills.practice(), bills.home()
    trial = [(alarms(known), known.off)]
    queues = [(alarms(part), part.off) for part in (home.take(rows) for rows in streams(home))]
    tried = {share: measure(euros_lost, trial, share) for share in CHECKS}
    found = {}
    for name in tried[0]:
        checks = min(CHECKS, key=lambda share: tried[share][name]["lost"] + price * share / 100)
        lost = measure(euros_lost, queues, checks)[name]["lost"]
        found[name] = {"checks": checks, "mistakes": lost, "checking": price * checks / 100}
    nothing = measure(euros_lost, queues, 0)[DOUBT]["lost"]
    found["check nothing"] = {"checks": 0, "mistakes": nothing, "checking": 0.0}
    found["check everything"] = {"checks": 100, "mistakes": 0.0, "checking": price}
    return {"price": price, "alarms": found}


def summary_price(result: dict) -> str:
    """The cheapest way to run each alarm at one price per check."""
    head = f"One check costs {result['price']:g} euros"
    rows = [(head, "checks per 100 bills", "mistakes", "+ checks", "= euros per bill")]
    for name, row in result["alarms"].items():
        costs = row["mistakes"], row["checking"], row["mistakes"] + row["checking"]
        rows.append((name, str(row["checks"]), *(f"{cost:.2f}" for cost in costs)))
    return core.table(rows, (30, 22, 11, 11, 19))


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
    rows.append(("at random", f"{BUDGET}%", "", f"{result['check nothing'] * (1 - BUDGET / 100):.1f}"))
    lines = [
        f"{result['bills']:,} bills, {100 * result['wrong']:.0f}% of the totals are wrong. "
        f"If nobody checks, {result['check nothing']:.1f} euros are lost per bill.\n",
        core.table(rows, (30, 21, 7, 21)),
    ]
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
        head = ("off by", "of mistakes", "of euros", "doubt", "lines", "first", "last", "best")
        rows = [head]
        for size, row in result["by size"].items():
            cells = [row["of the mistakes"], row["of the euros"], *(row[name] for name in names)]
            rows.append((size, *(f"{100 * value:.0f}%" for value in cells)))
        lines += ["", core.table(rows, (14, 12, 10, 8, 8, 8, 8, 8))]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The same alarms twice: by the mistakes they catch, and by the money they save."""
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    checks, nothing = result["checks"], result["check nothing"]
    colours = {DOUBT: core.BLUE, LINES: core.ORANGE, BEST: core.MUTED}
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
PRICE = 5  # euros for checking one bill by hand

print(w57.summary_price(w57.at_price(euros_lost, PRICE)))
""",
    "broken": """
def broken_euros_lost(doubt, off, checks):
    # Ring for every total that is less likely than a coin flip. (-log(0.5) is 0.69.)
    rings = doubt > 0.69
    caught = (off[rings] > 0).sum() / (off > 0).sum()
    return caught.item(), torch.where(rings, 0, off).mean().item()


show(w57, w57.experiment(broken_euros_lost, draws=0))
""",
}


if __name__ == "__main__":
    core.command(
        "W57", experiment, summary, draw, price=lambda euros: summary_price(at_price(euros_lost, euros))
    )
