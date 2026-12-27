"""W59: the alarm moves to other customers, and nobody touches the cut-off.

First it moves to a stand at the station, where people buy fewer things. Then every customer brings
a voucher. The textbook has a forecast for what happens to an alarm. We compare it with Qwen's.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core

ALARMS = 20  # of every 100 practice bills
Mix = tuple[float, float, float]
HOME, STAND = (1 / 3, 1 / 3, 1 / 3), (0.9, 0.1, 0.0)  # customers with two, three and four things
STEPS = (0, 0.2, 0.4, 0.6, 0.8, 1)  # the share of customers who come from the stand
VOUCHER = "a voucher"


def rates(rings: Tensor, wrong: Tensor, weight: Tensor) -> tuple[float, float, float]:
    """How good is an alarm when some bills come by more often than others?

    `rings` and `wrong` are booleans, one per total, and `weight` says how often each total comes
    by. Return three shares, all of them weighted:
    recall, the share of the wrong totals that ring,
    false alarms, the share of the right totals that ring,
    precision, the share of the alarms that point at a wrong total.
    """
    caught = weight[rings & wrong].sum()
    recall = caught / weight[wrong].sum()
    false_alarms = weight[rings & ~wrong].sum() / weight[~wrong].sum()
    return recall.item(), false_alarms.item(), (caught / weight[rings].sum()).item()


Rates = Callable[[Tensor, Tensor, Tensor], tuple[float, float, float]]


def forecast(recall: float, false_alarms: float, wrong: float) -> float:
    """The textbook's precision, if a share `wrong` of all totals is wrong.

    An alarm catches the share `recall` of the wrong totals and rings for the share `false_alarms`
    of the right ones. Both belong to the alarm and stay as they are. How many of its alarms point
    at a wrong total?
    """
    caught = recall * wrong
    return caught / (caught + false_alarms * (1 - wrong))


Forecast = Callable[[float, float, float], float]


def customers(answers: bills.Answers, mix: Mix = HOME) -> Tensor:
    """How often each total comes by, for a mix of customers with two, three and four things.

    The orders of a bill share its weight.
    """
    weight = torch.zeros(len(answers))
    for lines, share in zip((2, 3, 4), mix, strict=True):
        here = answers.lines == lines
        numbers, back = answers.bill[here].unique(return_inverse=True)
        weight[here] = share / len(numbers) / back.bincount()[back]
    return weight


def cut_off() -> float:
    """The doubt above which 20 of 100 practice bills ring."""
    return bills.practice().doubt.quantile(1 - ALARMS / 100).item()


def new_cut_off(answers: bills.Answers, weight: Tensor) -> float:
    """The doubt above which 20 of 100 of these customers ring. It needs no right answers."""
    order = answers.doubt.argsort(descending=True)
    so_far = weight[order].cumsum(0) / weight.sum()
    return answers.doubt[order[(so_far < ALARMS / 100).sum()]].item()


def measure(rates: Rates, answers: bills.Answers, cut: float, weight: Tensor) -> dict:
    rings, wrong = answers.doubt >= cut, answers.wrong
    recall, false_alarms, precision = rates(rings, wrong, weight)
    return {
        "wrong": (weight[wrong].sum() / weight.sum()).item(),
        "rings": (weight[rings].sum() / weight.sum()).item(),
        "recall": recall,
        "false alarms": false_alarms,
        "precision": precision,
    }


def spread(
    rates: Rates, answers: bills.Answers, cut: float, weight: Tensor, draws: int
) -> dict[str, list[float]]:
    """95% intervals over bills. A bill is drawn with all its orders."""
    numbers, back = answers.bill.unique(return_inverse=True)
    generator, found = torch.Generator().manual_seed(0), []
    for _ in range(draws):
        picks = torch.randint(len(numbers), (len(numbers),), generator=generator)
        times = picks.bincount(minlength=len(numbers))
        found.append(rates(answers.doubt >= cut, answers.wrong, weight * times[back]))
    low, high = torch.tensor(found).nanquantile(torch.tensor([0.025, 0.975]), dim=0).tolist()
    names = ("recall", "false alarms", "precision")
    return {name: [a, b] for name, a, b in zip(names, low, high, strict=True)}


def experiment(rates: Rates = rates, forecast: Forecast = forecast, draws: int = 500) -> dict:
    """Keep the cut-off from home, and count what the alarm does for other customers."""
    cut, home, voucher = cut_off(), bills.home(), bills.moved(VOUCHER)
    groups = {
        "home": (home, HOME),
        "the stand": (home, STAND),
        VOUCHER: (voucher, HOME),
        "both": (voucher, STAND),
    }
    known = rates(home.doubt >= cut, home.wrong, customers(home))[:2]
    path = []
    for share in STEPS:
        weight = (1 - share) * customers(home) + share * customers(home, STAND)
        found = measure(rates, home, cut, weight)
        path.append({"stand": share, "textbook": forecast(*known, found["wrong"])} | found)
    return {
        "sure": torch.exp(torch.tensor(-cut)).item(),
        "rows": {
            name: row(rates, answers, cut, mix, draws) for name, (answers, mix) in groups.items()
        },
        "path": path,
        "by lines": by_lines(rates, home, cut),
        "a few false alarms": a_few_false_alarms(rates, home, cut),
        "voucher": voucher_answers(voucher),
    }


def row(rates: Rates, answers: bills.Answers, cut: float, mix: Mix, draws: int) -> dict:
    weight = customers(answers, mix)
    found = measure(rates, answers, cut, weight)
    if draws:
        found["interval"] = spread(rates, answers, cut, weight, draws)
    return found | {"repaired": measure(rates, answers, new_cut_off(answers, weight), weight)}


def by_lines(rates: Rates, answers: bills.Answers, cut: float) -> dict:
    return {
        str(n): measure(rates, answers, cut, (answers.lines == n).float())
        for n in answers.lines.unique().tolist()
    }


def a_few_false_alarms(rates: Rates, home: bills.Answers, cut: float) -> dict:
    """How much does precision at the stand hang on the right totals with two lines?"""
    rings, right = home.doubt >= cut, (home.lines == 2) & ~home.wrong
    quiet = (right & ~rings).nonzero()[:, 0]
    found = {"right with two lines": right.sum().item(), "ring": (right & rings).sum().item()}
    for more in (1, 4):
        changed = rings.clone()
        changed[quiet[:more]] = True
        found[f"precision with {more} more"] = rates(changed, home.wrong, customers(home, STAND))[2]
    return found


def voucher_answers(part: bills.Answers) -> dict:
    """What does Qwen do with a voucher? It could take it off, forget it, or add it."""
    full = torch.tensor([sum(price for _, price in bill) for bill in part.asked])
    less, weight = full - part.right, customers(part)
    kinds = {
        "takes it off": part.said == part.right,
        "forgets it": part.said == full,
        "adds it": part.said == full + less,
    }
    two = part.lines == 2
    forgot = kinds["forgets it"] & two
    return {name: (weight[kind].sum() / weight.sum()).item() for name, kind in kinds.items()} | {
        "forgets it, two lines": (forgot.sum() / two.sum()).item(),
        "sure when it does": torch.exp(-part.doubt[forgot].median()).item()
        if forgot.any()
        else 0.0,
    }


def first_forgotten() -> str:
    """The first bill with two lines where Qwen forgets the voucher."""
    part = bills.moved(VOUCHER)
    full = torch.tensor([sum(price for _, price in bill) for bill in part.asked])
    row = ((part.said == full) & (part.lines == 2)).nonzero()[0].item()
    bill, total = part.show(row).split("\nTotal: ")
    return f"{bill}\nvoucher: -{full[row] - part.right[row]}\nTotal: {total}"


def elsewhere(rates: Rates, name: str = "home", mix: Mix = HOME, draws: int = 500) -> str:
    """The same alarm for bills written in another way, or for another mix of customers."""
    cut, home = cut_off(), bills.home()
    found = {"home": row(rates, home, cut, HOME, draws)}
    if name == "home":
        found["your customers"] = row(rates, home, cut, mix, draws)
    else:
        found[name] = row(rates, bills.moved(name), cut, mix, draws)
    return core.table(cells(found), WIDTHS)


HEAD = ("The old cut-off", "wrong totals", "all that ring", "recall", "false alarms", "precision")
WIDTHS = (20, 13, 14, 16, 14, 16)


def cells(rows: dict) -> list[tuple[str, ...]]:
    def shown(found: dict, key: str) -> str:
        text = f"{100 * found[key]:.0f}%"
        if "interval" in found:
            low, high = found["interval"][key]
            text += f" ({100 * low:.0f} to {100 * high:.0f})"
        return text

    lines = [HEAD]
    for name, found in rows.items():
        wrong, rings, false = (
            f"{100 * found[key]:.0f}%" for key in ("wrong", "rings", "false alarms")
        )
        cells = wrong, rings, shown(found, "recall"), false, shown(found, "precision")
        lines.append((name, *cells))
    return lines


def summary(result: dict) -> str:
    """The alarm at home and at the stand, at the cut-off from the practice bills."""
    first, last, few = result["path"][0], result["path"][-1], result["a few false alarms"]
    says = first["recall"], first["false alarms"], last["textbook"]
    lines = cells({name: result["rows"][name] for name in ("home", "the stand")})
    lines.append(("  your forecast", "", "", *(f"{100 * share:.0f}%" for share in says)))
    ring = ", ".join(
        f"{n} lines {100 * found['recall']:.0f}%" for n, found in result["by lines"].items()
    )
    one, four = (100 * few[f"precision with {more} more"] for more in (1, 4))
    return (
        f"{core.table(lines, WIDTHS)}\n\nRecall at home by length: {ring}.\n"
        f"Of the {few['right with two lines']:,} right totals with two lines, {few['ring']} ring. "
        f"With 1 more, precision at the stand\nwould be {one:.0f}%, and with 4 more {four:.0f}%."
    )


def summary_repair(result: dict) -> str:
    """The same customers, with a cut-off that rings for 20 of 100 of them."""
    rows = [("A new cut-off", *HEAD[1:])]
    for name, found in result["rows"].items():
        new = found["repaired"]
        rows.append((name, *(f"{100 * share:.0f}%" for share in new.values())))
    return core.table(rows, WIDTHS)


def summary_voucher(result: dict) -> str:
    """What Qwen does with the voucher, and what the alarm does."""
    found = result["voucher"]
    share = {name: f"{100 * value:.0f}%" for name, value in found.items()}
    kinds = ", ".join(f"{name} {share[name]}" for name in list(found)[:3])
    return (
        f"{core.table(cells(result['rows']), WIDTHS)}\n\n"
        f"Qwen {kinds}. With two lines it forgets it in {share['forgets it, two lines']}\n"
        f"of its answers, and is typically {share['sure when it does']} sure then."
    )


def draw(result: dict) -> Figure:
    """The textbook's forecast as lines, and what Qwen's alarm did as dots."""
    figure, axis = plt.subplots(figsize=(8.2, 4.3), layout="constrained")
    rows = result["path"]
    x = [100 * row["stand"] for row in rows]
    says = {
        "precision": [100 * row["textbook"] for row in rows],
        "recall": [100 * rows[0]["recall"]] * len(rows),
    }
    labels = []
    for key, colour in (("precision", core.BLUE), ("recall", core.ORANGE)):
        axis.plot(x, says[key], "--", color=colour, linewidth=1.8)
        axis.plot(x, [100 * row[key] for row in rows], "o", color=colour, markersize=8)
        labels.append((says[key][-1], f"{key}, your forecast", colour, "normal"))
        labels.append((100 * rows[-1][key], f"{key}, Qwen's alarm", colour, "bold"))
    y = -math.inf
    for end, label, colour, weight in sorted(labels):
        y = max(end, y + 6)  # keep the labels apart
        axis.text(x[-1] + 3, y, label, color=colour, va="center", fontweight=weight)
    axis.set_xlim(-5, 138)
    axis.set_ylim(-3, 105)
    axis.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
    axis.set_xticks(x, [f"{value:.0f}" for value in x])
    axis.set_xlabel("Customers who come from the stand (of every 100)", color=core.MUTED, x=0.38)
    core.style(axis, grid="y")
    return core.titled(figure, "At the stand, the alarm goes quiet")


def check(function: Rates) -> None:
    rings = torch.tensor([1, 0, 1, 0, 0, 1]).bool()
    wrong = torch.tensor([1, 1, 0, 0, 0, 1]).bool()
    weight = torch.tensor([1.0, 9.0, 2.0, 5.0, 3.0, 2.0])
    found = function(rings, wrong, weight)
    assert len(found) == 3, "Return recall, false alarms and precision, in this order."
    got = [round(float(value), 3) for value in found]
    assert got != [0.667, 0.333, 0.667], "You counted totals. Count how often each one comes by."
    assert got[0] == 0.25, (
        f"Wrong totals come by 12 times and ring 3 times, so recall is 0.25. Yours is {got[0]}."
    )
    assert got[1] != 0.4, (
        "This is the share of the alarms that are false. We want the share of the right totals "
        "that ring."
    )
    assert got[1] == 0.2, (
        f"Right totals come by 10 times and ring 2 times, so this is 0.2. Yours is {got[1]}."
    )
    assert got[2] != 0.4, "This is the share of the alarms that are false. Return the true ones."
    assert got[2] == 0.6, (
        f"The alarm rings 5 times, 3 of them for a wrong total: precision is 0.6. Yours is {got[2]}."
    )


def check_forecast(function: Forecast) -> None:
    # Of 100 totals, 20 are wrong and 10 of these ring. Of the 80 right ones, 8 ring.
    found = function(0.5, 0.1, 0.2)
    assert abs(found - 0.5 / 0.6) > 1e-3, (
        "Weigh the two shares by how many wrong and how many right totals there are."
    )
    assert abs(found - 10 / 18) < 1e-6, (
        "Of 100 totals, let 20 be wrong. With a recall of 0.5, 10 of them ring. A tenth of the 80 "
        f"right ones ring, too. So 10 of 18 alarms are true, or 0.556. You returned {found:.3f}."
    )
    assert function(0.4, 0.02, 1.0) == 1, "If every total is wrong, every alarm is true."


CELLS = {
    "look": """
print(*(home.take(home.bill == bill).show(0) for bill in (0, 1)), sep="\\n\\n")
""",
    "test": """
w59.check(rates)
w59.check_forecast(forecast)
result = w59.experiment(rates, forecast)
show(w59, result)
""",
    "voucher": """
print(w59.first_forgotten(), w59.summary_voucher(result), sep="\\n\\n")
""",
    "repair": """
print(w59.summary_repair(result))
""",
    "broken": """
def broken_rates(rings, wrong, weight):
    # Every stored total counts once, whoever the customers are.
    caught = (rings & wrong).sum()
    false_alarms = (rings & ~wrong).sum() / (~wrong).sum()
    return (caught / wrong.sum()).item(), false_alarms.item(), (caught / rings.sum()).item()


print(w59.summary(w59.experiment(broken_rates, forecast, draws=0)))
""",
    "yours": """
print(w59.elsewhere(rates, "German"))  # or "a sentence"

mix = (0.9, 0.05, 0.05)  # customers with two, three and four things
print()
print(w59.elsewhere(rates, mix=mix))
""",
}


if __name__ == "__main__":
    core.command(
        "W59",
        experiment,
        summary,
        draw,
        voucher=lambda: f"{first_forgotten()}\n\n{summary_voucher(experiment(draws=0))}",
        repair=lambda: summary_repair(experiment(draws=0)),
    )
