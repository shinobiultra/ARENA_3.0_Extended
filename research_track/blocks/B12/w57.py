"""W57: a person can check 20 of every 100 bills. Which ones should it be?

Every alarm gets the same number of checks. We count the wrong totals that it finds, and the euros
that are lost anyway.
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
LAST, FIRST = "doubt about the last digit", "doubt about the first digit"
DOUBT, BEST = "doubt about the whole total", "the best possible"
LINES, LARGEST, DETECTIVE = "the longest bills", "the largest totals", "the detective"
SIZES = {"below 10": (1, 9), "10 to 99": (10, 99), "100 or more": (100, 10**9)}


def euros_lost(doubt: Tensor, off: Tensor, checks: int) -> tuple[float, float]:
    """Check the most doubtful bills by hand and let the others go out.

    `off` says by how many euros each total is wrong, and `checks` how many bills you can check.
    Assume at least one total is wrong. Use exactly `checks`, even for ties. A checked bill is
    put right. Return the share of the wrong totals that you caught, and the euros that are
    still lost per bill, counted over all bills.
    """
    checked = doubt.argsort(descending=True, stable=True)[:checks]
    lost = off.clone()
    lost[checked] = 0
    caught = (off[checked] > 0).sum() / (off > 0).sum()
    return caught.item(), lost.mean().item()


EurosLost = Callable[[Tensor, Tensor, int], tuple[float, float]]


def practice_order(part: bills.Answers) -> Tensor:
    """The file puts the shortest bills first. Shuffle once, the same way for every alarm."""
    return torch.randperm(len(part), generator=torch.Generator().manual_seed(0))


def ranks(score: Tensor, mixed: Tensor | None = None) -> Tensor:
    """Draw lots by queue order. At home the queue is already shuffled by `streams`.

    Give each bill a distinct rank so that even a sort that rearranges ties checks the same
    bills. Adding noise to a learner's scores could reverse two that were only close.
    """
    if mixed is None:
        order = score.argsort(descending=True, stable=True)
    else:
        order = mixed[score[mixed].argsort(descending=True, stable=True)]
    return (len(score) - order.argsort()).float()


def alarms(
    answers: bills.Answers, lots: int | None = 0, *, mixed: Tensor | None = None
) -> dict[str, Tensor]:
    """Ways to put the bills in a queue. The highest score is checked first.

    Many bills have equally many lines or the same total. We draw lots among them, by adding a
    random number below 1. For doubts we use the shuffled queue order (`mixed` on practice
    bills). `lots` is the seed for the whole numbers, and with None all ties stay.
    The best possible queue knows by how much each total is off. No real alarm does.
    """
    whole = {LINES: answers.lines, LARGEST: answers.said, BEST: answers.off}
    if lots is not None:
        generator = torch.Generator().manual_seed(lots)
        whole = {n: s + torch.rand(len(s), generator=generator) for n, s in whole.items()}
    scores = {
        LAST: answers.last,
        FIRST: answers.first,
        DOUBT: answers.doubt,
        **{name: score.float() for name, score in whole.items()},
    }
    if lots is None:
        return scores
    return {name: ranks(score, mixed) for name, score in scores.items()}


def streams(home: bills.Answers, each: int = 400, turns: int = 6) -> list[Tensor]:
    """Six queues of customers with `each` bills of every length, one order per bill.

    Cycle through the orders with a numeric answer. A few have to repeat when Qwen didn't
    give a number in every order.
    """
    first = {n: home.bill[home.lines == n].unique()[:each] for n in home.lines.unique().tolist()}
    rows = [(home.bill == one).nonzero()[:, 0] for one in torch.cat(list(first.values()))]
    mixed = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0))
    return [
        torch.stack([rows[i][(i + turn) % len(rows[i])] for i in mixed.tolist()])
        for turn in range(turns)
    ]


Queue = tuple[dict[str, Tensor], Tensor]  # the score of every alarm, and what each miss costs


def measure(euros_lost: EurosLost, queues: list[Queue], share: int) -> dict:
    """The average over the queues, for each alarm: caught and euros lost."""
    found: dict[str, dict[str, float]] = {}
    for scores, off in queues:
        for name, score in scores.items():
            row = found.setdefault(name, {"caught": 0.0, "lost": 0.0})
            pair = euros_lost(score, off, round(share * len(off) / 100))
            for key, value in zip(row, pair, strict=True):
                row[key] += value / len(queues)
    return found


def detective(queues: list[Queue], share: int) -> dict[str, float]:
    """Somebody who knows which totals are wrong, but not by how much.

    She picks by lot among them. So she saves the same share of the euros as of the mistakes, on
    average over many lots.
    """
    found = {"caught": 0.0, "lost": 0.0}
    for _, off in queues:
        caught = min(1, share / 100 / (off > 0).float().mean().item())
        found["caught"] += caught / len(queues)
        found["lost"] += (1 - caught) * off.mean().item() / len(queues)
    return found


def experiment(euros_lost: EurosLost = euros_lost, draws: int = DRAWS, lots: bool = True) -> dict:
    """Give every alarm the same number of checks, then count what each one misses."""
    home = bills.home()
    picks = streams(home)
    parts = [home.take(rows) for rows in picks]
    queues = [(alarms(part, turn if lots else None), part.off) for turn, part in enumerate(parts)]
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
        f"at {BUDGET}": at_budget | {DETECTIVE: detective(queues, BUDGET)},
    }
    if draws:
        result["pays"] = {name: pays(row["lost"], everyone) for name, row in at_budget.items()}
        result["prices"] = by_price(euros_lost)
        result["differences"] = differences(euros_lost, queues, draws)
        result["by size"] = by_size(queues)
    return result


def pays(lost: float, off: Tensor) -> list[float]:
    """The prices at which 20 checks per 100 bills beat checking everything and nothing."""
    share = BUDGET / 100
    return [lost / (1 - share), (off.mean().item() - lost) / share]


def differences(euros_lost: EurosLost, queues: list[Queue], draws: int) -> dict:
    """Four comparisons at the same number of checks, with intervals over bills."""
    generator = torch.Generator().manual_seed(0)
    count = len(queues[0][1])
    kept: dict[str, dict[str, list[float]]] = {}
    pairs = {
        "Last digit minus first digit": (LAST, FIRST),
        "Longest bills minus whole total": (LINES, DOUBT),
        "Largest totals minus whole total": (LARGEST, DOUBT),
        "Detective minus largest totals": (DETECTIVE, LARGEST),
    }
    for draw in range(draws + 1):
        rows = torch.randint(count, (count,), generator=generator) if draw else torch.arange(count)
        again = [({n: s[rows] for n, s in scores.items()}, off[rows]) for scores, off in queues]
        found = measure(euros_lost, again, BUDGET) | {DETECTIVE: detective(again, BUDGET)}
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
        for queues in (
            [(alarms(known, mixed=practice_order(known)), known.off)],
            [(alarms(part, turn), part.off) for turn, part in enumerate(parts)],
        )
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
    names = (LAST, FIRST, DOUBT, LARGEST, "check nothing", "check everything")
    rows = [("One check costs (euros)", *(f"{price:g}" for price in result["prices"]))]
    rows += [(name, *(f"{cost:.1f}" for cost in found[name]["euros"])) for name in names]
    checks = [("Checks per 100 bills", *[""] * len(result["prices"]))]
    checks += [(name, *map(str, found[name]["checks"])) for name in names[:4]]
    return f"{core.table(rows, widths)}\n\n{core.table(checks, widths)}"


def by_size(queues: list[Queue]) -> dict:
    """How many mistakes are small, large or huge, and how many of them each alarm finds."""
    found = {}
    for size, (low, high) in SIZES.items():
        row = {"of the mistakes": 0.0, "of the euros": 0.0}
        for scores, off in queues:
            inside = (off >= low) & (off <= high)
            row["of the mistakes"] += (inside.sum() / (off > 0).sum()).item() / len(queues)
            row["of the euros"] += (off[inside].sum() / off.sum()).item() / len(queues)
            for name, score in scores.items():
                rung = score.argsort(descending=True, stable=True)[: BUDGET * len(off) // 100]
                share = (inside[rung].sum() / inside.sum()).item()
                row[name] = row.get(name, 0.0) + share / len(queues)
        found[size] = row
    return found


def summary(result: dict) -> str:
    """What each alarm catches and misses at the same number of checks."""
    nothing = result["check nothing"]
    rows = [(f"{BUDGET} checks per 100 bills", "wrong totals caught", "euros lost per bill")]
    for name, row in result[f"at {BUDGET}"].items():
        rows.append((name, f"{100 * row['caught']:.0f}%", f"{row['lost']:.1f}"))
    rows.append(("at random", f"{BUDGET}%", f"{nothing * (1 - BUDGET / 100):.1f}"))
    checks = round(result["bills"] * BUDGET / 100)
    head = (
        f"{result['bills']:,} bills, {checks:,} checks allowed, "
        f"{100 * result['wrong']:.0f}% wrong. "
        f"If nobody checks, {nothing:.1f} euros are lost per bill.\n"
    )
    lines = [head, core.table(rows, (30, 21, 21))]
    if "differences" in result:
        lines.append("")
        for label, row in result["differences"].items():
            caught, lost = row["caught"], row["lost"]
            (a, b), (c, d) = caught["interval"], lost["interval"]
            lines.append(
                f"{label}: caught {100 * caught['mean']:+.0f} points ({100 * a:+.0f} to "
                f"{100 * b:+.0f}), lost {lost['mean']:+.1f} euros ({c:+.1f} to {d:+.1f})"
            )
        short = ("last", "first", "whole", "longest", "largest", "best")
        rows = [("Mistakes of", "mistakes", "euros", *short)]
        for size, row in result["by size"].items():
            cells = [f"{100 * value:.0f}%" for value in row.values()]
            rows.append((f"{size} euros", *cells))
        lines += ["", "Which mistakes are they, and how many of them does each alarm find?"]
        lines.append(core.table(rows, (20, 10, 8, *[9] * len(short))))
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Two digits as alarms: by the mistakes they catch, and by the money they save."""
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), layout="constrained")
    checks, nothing = result["checks"], result["check nothing"]
    colours = {LAST: core.ORANGE, FIRST: core.BLUE}
    at = checks.index(BUDGET)
    for axis, key, scale in zip(axes, ("caught", "lost"), (100, 1), strict=True):
        random = [share if key == "caught" else nothing * (1 - share / 100) for share in checks]
        axis.plot(checks, random, ":", color=core.MUTED, linewidth=1.5)
        best = [scale * value for value in result["alarms"][BEST][key]]
        axis.plot(checks, best, color=core.MUTED, linewidth=1.2)
        for name, colour in colours.items():
            values = [scale * value for value in result["alarms"][name][key]]
            axis.plot(checks, values, color=colour, linewidth=2.4, label=name)
            axis.plot(BUDGET, values[at], "o", color=colour, markersize=8, zorder=4)
            other = result["alarms"][FIRST if name == LAST else LAST][key][at]
            up = values[at] > scale * other
            left = up == (key == "caught")  # beside the curve, where there's room
            axis.annotate(
                f"{values[at]:.0f}%" if key == "caught" else f"{values[at]:.1f}",
                (BUDGET, values[at]),
                (-9 if left else 9, 5 if up else -5),
                textcoords="offset points",
                ha="right" if left else "left",
                va="bottom" if up else "top",
                color=colour,
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                zorder=3,
            )
        axis.axvline(BUDGET, color=core.GRID, linewidth=1.5, zorder=0)
        axis.set_xlabel("Bills checked by hand (of every 100)", color=core.MUTED)
        core.style(axis, "y")
        axis.set_xlim(0, 100)
    axes[0].set_title("Wrong totals caught (%)", loc="left", color=core.INK, fontsize=11)
    axes[1].set_title("Euros still lost per bill", loc="left", color=core.INK, fontsize=11)
    axes[0].set_ylim(0, 103)
    axes[1].set_ylim(0, None)
    axes[0].text(72, 62, "at random", color=core.MUTED)
    axes[0].text(24, 78, "the best\npossible", color=core.MUTED, ha="center")
    axes[1].legend(frameon=False, labelcolor="linecolor", fontsize=11, loc="upper right")
    return core.titled(
        figure, "At 20 checks per 100 bills, the digit that finds more mistakes loses more money"
    )


def check(function: EurosLost) -> None:
    doubt = torch.tensor([0.1, 3.0, 0.5, 2.0, 0.2, 0.4, 0.3])
    off = torch.tensor([6.0, 0.0, 100.0, 10.0, 0.0, 14.0, 20.0])
    before = doubt.clone(), off.clone()
    found = function(doubt, off, 2)
    assert torch.equal(doubt, before[0]) and torch.equal(off, before[1]), (
        "Your function changed the tensors it was given. Work on a copy."
    )
    assert isinstance(found, (tuple, list)) and len(found) == 2, (
        "Return two numbers: the share of wrong totals caught, and the euros lost per bill."
    )
    caught, lost = (float(value) for value in found)
    assert caught > 0, "`checks` is a number of bills. With 2, somebody checks two of these seven."
    assert abs(lost - 144 / 7) > 1e-3, (
        "You checked the least doubtful bills. Start with the most doubtful one."
    )
    assert abs(caught - 1 / 2) > 1e-6, (
        "This is the share of your checks that found a mistake. Divide by the number of wrong "
        "totals instead."
    )
    assert abs(caught - 2 / 5) > 1e-6, (
        "The first bill you check is right. Count only the wrong totals that you find."
    )
    assert abs(caught - 1 / 5) < 1e-6, (
        f"Two checks find 1 of the 5 wrong totals here. You returned {caught:.2f}."
    )
    assert abs(lost - 28) > 1e-3, "Divide by all seven bills, also by the ones you checked."
    assert abs(lost - 20) < 1e-5, (
        "Four of the seven bills go out with mistakes, 140 euros in all, which is 20 euros per "
        f"bill. You returned {lost:.1f}."
    )
    assert abs(function(doubt, off, 0)[1] - 150 / 7) < 1e-4, (
        "Without any checks, all the mistakes go out."
    )
    assert function(doubt, off, 7)[1] == 0, "With seven checks, nothing should be lost."
    close = function(torch.tensor([0.302, 0.304, 0.303, 0.301]), torch.tensor([1.0, 2, 4, 8]), 2)
    assert abs(close[1] - 9 / 4) < 1e-5, (
        "These four doubts are close, from 0.301 to 0.304, and still the two highest come first. "
        "Don't round them."
    )
    tied = function(torch.ones(4), torch.full((4,), 8.0), 2)
    assert abs(tied[0] - 0.5) < 1e-6 and abs(tied[1] - 4) < 1e-5, (
        "Four bills have the same doubt, and you may check two. You checked "
        f"{round(4 * tied[0])}. Keep to the number of checks when there's a tie."
    )
    # One of eight bills is wrong, each in turn. Without a hint, one check can't always find it.
    lucky = sum(function(torch.ones(8), 9.0 * one, 1)[0] for one in torch.eye(8))
    assert lucky < 7.5, (
        "All bills have the same doubt here, and still you always find the one that's wrong. Don't "
        "let `off` decide a tie. In a shop, nobody knows it."
    )
    print("Your euros_lost works.\n")


def yours(
    euros_lost: EurosLost, alarm: Callable[[bills.Answers], Tensor], final: bool = False
) -> str:
    """Your own alarm next to Qwen's doubt, on the practice bills. If it's final, also at home."""
    known = bills.practice()
    groups = {"practice bills": [known.take(practice_order(known))]}
    if final:
        home = bills.home()
        groups["at home"] = [home.take(rows) for rows in streams(home)]
    rows = [(f"{BUDGET} checks per 100 bills", *groups)], [("your alarm",), (DOUBT,)]
    for parts in groups.values():
        queues = [
            ({"yours": ranks(alarm(part)), DOUBT: ranks(part.doubt)}, part.off) for part in parts
        ]
        found = measure(euros_lost, queues, BUDGET)
        for i, row in enumerate(found.values()):
            rows[1][i] += (f"{100 * row['caught']:.0f}% caught, {row['lost']:.1f} euros lost",)
    return core.table(rows[0] + rows[1], (28, *[30] * len(groups)))


def who_pays(euros_lost: EurosLost, a_miss_costs: Callable[[bills.Answers], Tensor]) -> str:
    """Euros lost per bill for every alarm, by the shop's price of a miss and then by yours."""
    home = bills.home()
    parts = [home.take(rows) for rows in streams(home)]
    ways = [lambda part: part.off, a_miss_costs]
    columns = []
    for costs in ways:
        queues = [(alarms(part, turn), costs(part).float()) for turn, part in enumerate(parts)]
        nothing = sum(off.mean().item() for _, off in queues) / len(queues)
        lost = {n: row["lost"] for n, row in measure(euros_lost, queues, BUDGET).items()}
        del lost[BEST]
        columns.append({**lost, "at random": nothing * (1 - BUDGET / 100), "no checks": nothing})
    rows = [("Euros lost per bill", "either way", "your price")]
    rows += [(name, *(f"{column[name]:.1f}" for column in columns)) for name in columns[0]]
    return core.table(rows, (30, 12, 12))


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
    # Whoever has the same score as the last bill we check gets checked, too. That's only fair.
    last = doubt.sort(descending=True).values[max(checks, 1) - 1]
    checked = doubt >= last
    caught = (off[checked] > 0).sum() / (off > 0).sum()
    return caught.item(), torch.where(checked, 0, off).mean().item()


print(w57.summary(w57.experiment(broken_euros_lost, draws=0, lots=False)))
""",
    "who-pays": """
def a_miss_costs(part):
    return (part.right - part.said).clamp(min=0)  # only what the shop loses itself


print(w57.who_pays(euros_lost, a_miss_costs))
""",
    "yours": """
def my_alarm(part):
    # part.doubt, part.first, part.last, part.lines, part.said, or anything you make of them.
    # part.right, part.off and part.wrong need a calculator, and the shop has none.
    return part.doubt


print(w57.yours(euros_lost, my_alarm))  # when you've chosen one, add final=True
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
