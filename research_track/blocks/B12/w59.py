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

from . import bills, core, w56, w58, w60

ALARMS = 20  # of every 100 customers, when we set a new cut-off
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


def new_cut_off(answers: bills.Answers, weight: Tensor) -> float:
    """The doubt above which 20 of 100 of these customers ring. It needs no right answers."""
    order = answers.doubt.argsort(descending=True)
    so_far = weight[order].cumsum(0) / weight.sum()
    return answers.doubt[order[(so_far < ALARMS / 100).sum()]].item()


def ranking(doubt: Tensor, wrong: Tensor, weight: Tensor) -> float:
    """Pick a wrong and a right total among these customers. How often has the wrong one more doubt?

    This looks at the order alone, so no cut-off can change it.
    """
    steps, order = doubt[~wrong].sort()
    so_far = torch.cat([torch.zeros(1), weight[~wrong][order].cumsum(0)])
    below, up_to = (
        so_far[torch.searchsorted(steps, doubt[wrong], right=side)] for side in (False, True)
    )
    return (weight[wrong] @ (below + up_to) / 2 / weight[wrong].sum() / so_far[-1]).item()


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
        drawn = weight * times[back]
        doubt, wrong = answers.doubt, answers.wrong
        found.append([*rates(doubt >= cut, wrong, drawn), ranking(doubt, wrong, drawn)])
    low, high = torch.tensor(found).nanquantile(torch.tensor([0.025, 0.975]), dim=0).tolist()
    names = ("recall", "false alarms", "precision", "ranking")
    return {name: [a, b] for name, a, b in zip(names, low, high, strict=True)}


def experiment(rates: Rates = rates, forecast: Forecast = forecast, draws: int = 500) -> dict:
    """Keep the cut-off from home, and count what the alarm does for other customers."""
    cut, home, voucher = w58.old_cut_off(), bills.home(), bills.moved(VOUCHER)
    groups = {
        "home": (home, HOME),
        "the stand": (home, STAND),
        VOUCHER: (voucher, HOME),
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
        "voucher": voucher_answers(voucher),
        **voucher_pairs(voucher),
    }


def voucher_pairs(answers: bills.Answers) -> dict:
    """Hold the items fixed, then also hold the discount fixed. Each eligible bill gets one vote."""
    doubt, wrong, bill, total = answers.doubt, answers.wrong, answers.bill, answers.right
    loose = w56.same_bill(doubt, wrong, bill)
    # The items fix the subtotal. Equal correct totals within a bill imply equal discounts.
    matched = w60.with_rival_fixed(doubt, wrong, bill, total)
    possible = kept = varies = 0
    for key in bill.unique():
        rows = bill == key
        a, b = total[rows & wrong], total[rows & ~wrong]
        possible += len(a) * len(b)
        kept += int((a[:, None] == b[None, :]).sum())
        varies += int(total[rows].unique().numel() > 1)
    return {
        "items only": [loose.mean().item(), *core.interval(loose)],
        "same bill, with a voucher": [matched.mean().item(), *core.interval(matched)],
        "voucher comparison": {
            "bills": len(bill.unique()),
            "discount varies": varies,
            "bills with pairs": len(loose),
            "pairs": possible,
            "matched bills": len(matched),
            "matched pairs": kept,
        },
    }


def row(rates: Rates, answers: bills.Answers, cut: float, mix: Mix, draws: int) -> dict:
    weight = customers(answers, mix)
    found = measure(rates, answers, cut, weight)
    if draws:
        found["interval"] = spread(rates, answers, cut, weight, draws)
    return found | {
        "ranking": ranking(answers.doubt, answers.wrong, weight),
        "by lines alone": ranking(answers.lines.float(), answers.wrong, weight),
        "repaired": measure(rates, answers, new_cut_off(answers, weight), weight),
    }


def by_lines(rates: Rates, answers: bills.Answers, cut: float) -> dict:
    return {
        str(n): measure(rates, answers, cut, (answers.lines == n).float())
        for n in answers.lines.unique().tolist()
    }


def with_false_alarms(rates: Rates, more: int = 1) -> str:
    """Let a few right totals with two lines ring by mistake. What happens to precision?"""
    cut, home = w58.old_cut_off(), bills.home()
    rings, right = home.doubt >= cut, (home.lines == 2) & ~home.wrong
    changed = rings.clone()
    changed[(right & ~rings).nonzero()[:more, 0]] = True
    rows = [("Precision", "as it was", f"with {more} more")]
    for name, mix in (("home", HOME), ("the stand", STAND)):
        weight = customers(home, mix)
        before, after = (rates(some, home.wrong, weight)[2] for some in (rings, changed))
        rows.append((name, f"{100 * before:.0f}%", f"{100 * after:.0f}%"))
    return (
        f"Of the {right.sum().item():,} right totals with two lines, {(right & rings).sum().item()} "
        f"ring.\n\n{core.table(rows, (12, 12, 14))}"
    )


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


def voucher_example() -> str:
    """The first bill with two lines where Qwen forgets the voucher."""
    part = bills.moved(VOUCHER)
    full = torch.tensor([sum(price for _, price in bill) for bill in part.asked])
    row = ((part.said == full) & (part.lines == 2)).nonzero()[0].item()
    bill, total = part.show(row).split("\nTotal: ")
    return f"{bill}\nvoucher: -{full[row] - part.right[row]}\nTotal: {total}"


def elsewhere(rates: Rates, name: str = "home", mix: Mix = HOME, draws: int = 500) -> str:
    """The same alarm for bills written in another way, or for another mix of customers.

    The first row is the alarm at home, for comparison. You've seen its intervals before.
    """
    cut, home = w58.old_cut_off(), bills.home()
    found = {"home": row(rates, home, cut, HOME, draws=0)}
    if name == "home":
        found["your customers"] = row(rates, home, cut, mix, draws)
    else:
        found[name] = row(rates, bills.moved(name), cut, mix, draws)
    return core.table(cells(found), WIDTHS)


HEAD = ("The old cut-off", "wrong totals", "all that ring", "recall", "false alarms", "precision")
WIDTHS = (20, 13, 14, 16, 14, 16)


def percent(found: dict, key: str) -> str:
    """A share, and its interval if we have one."""
    text = f"{100 * found[key]:.0f}%"
    if key in found.get("interval", {}):
        low, high = found["interval"][key]
        text += f" ({100 * low:.0f} to {100 * high:.0f})"
    return text


def cells(rows: dict) -> list[tuple[str, ...]]:
    lines = [HEAD]
    for name, found in rows.items():
        false = f"{100 * found['false alarms']:.3f}%"
        shares = (percent(found, key) for key in ("wrong", "rings", "recall", "precision"))
        wrong, rings, recall, precision = shares
        lines.append((name, wrong, rings, recall, false, precision))
    return lines


def summary(result: dict) -> str:
    """The alarm at home and at the stand, at the cut-off from the practice bills."""
    first, last = result["path"][0], result["path"][-1]
    says = first["recall"], first["false alarms"], last["textbook"]
    lines = cells({name: result["rows"][name] for name in ("home", "the stand")})
    lines.append(("  your forecast", "", "", *(f"{100 * share:.0f}%" for share in says)))
    return (
        core.table(lines, WIDTHS)
        + f"\nForecast inputs: recall {first['recall']:.3%}, false alarms {first['false alarms']:.3%},"
        + f" wrong at the stand {last['wrong']:.3%}. Precision {last['textbook']:.2%}."
    )


def summary_lengths(result: dict) -> str:
    """Which mistakes ring at home, by the number of lines."""
    found = result["by lines"].items()
    return "Recall at home: " + ", ".join(f"{n} lines {percent(row, 'recall')}" for n, row in found)


def wordings() -> str:
    """The alarm for bills in German, and for bills written as a sentence."""
    return "\n\n".join(elsewhere(rates, name) for name in ("German", "a sentence"))


def summary_repair(result: dict) -> str:
    """The same customers, with a cut-off that rings for 20 of 100 of them."""
    rows = [("A new cut-off", *HEAD[1:], "ranking", "by lines alone")]
    for name, found in result["rows"].items():
        shares = (f"{100 * share:.0f}%" for share in found["repaired"].values())
        rows.append((name, *shares, percent(found, "ranking"), percent(found, "by lines alone")))
    counts = result["voucher comparison"]
    loose, left, right = (f"{100 * value:.0f}" for value in result["items only"])
    score, low, high = (f"{100 * value:.0f}" for value in result["same bill, with a voucher"])
    return (
        f"{core.table(rows, (15, 13, 15, 8, 14, 11, 16, 16))}\n\n"
        f"The voucher changes with the order on {counts['discount varies']} of {counts['bills']} bills.\n"
        f"W56's test, averaging within each bill first, then across bills:\n"
        f"Same items: {counts['pairs']} pairs on {counts['bills with pairs']} bills. "
        f"The wrong total wins {loose} of 100 ({left} to {right}).\n"
        f"Same items and voucher: {counts['matched pairs']} pairs on {counts['matched bills']} bills. "
        f"It wins {score} of 100 ({low} to {high})."
    )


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
    rings = torch.tensor([1, 0, 1, 0, 0, 1, 1]).bool()
    wrong = torch.tensor([1, 1, 0, 0, 0, 1, 1]).bool()
    weight = torch.tensor([1.0, 9.0, 2.0, 5.0, 3.0, 2.0, 0.0])
    before = [each.clone() for each in (rings, wrong, weight)]
    seen, found = (function(rings[:n], wrong[:n], weight[:n]) for n in (6, 7))
    assert all(map(torch.equal, (rings, wrong, weight), before)), (
        "Your function changed the tensors it was given. Work on a copy."
    )
    assert len(found) == 3, "Return recall, false alarms and precision, in this order."
    got = [round(float(value), 3) for value in found]
    assert got not in ([0.667, 0.333, 0.667], [0.75, 0.333, 0.75]), (
        "You counted totals. Count how often each one comes by."
    )
    assert got == [round(float(value), 3) for value in seen], (
        "The last total has a weight of 0, so it never comes by. It shouldn't change anything."
    )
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
    small = function(rings, wrong, weight / 70)
    assert all(abs(a - b) < 1e-5 for a, b in zip(small, found, strict=True)), (
        "A weight can be a fraction, such as 0.03. Add the weights up as they are."
    )
    uneven = function(rings, wrong, torch.tensor([1.0, 4.0, 2.0, 3.0, 2.0, 1.0, 1.0]))
    assert all(abs(a - b) < 1e-5 for a, b in zip(uneven, (3 / 7, 2 / 7, 3 / 5), strict=True)), (
        "Keep the fractions until you print the table. Three of seven wrong totals ring here."
    )
    print("Your rates works.")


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
    assert abs(function(0.25, 0.2, 0.4) - 5 / 11) < 1e-6, (
        "Your formula works for one alarm and not for another. Use all three arguments."
    )
    assert abs(function(0.3, 0.07, 0.03) - 0.009 / (0.009 + 0.0679)) < 1e-6, (
        "A forecast can involve less than one expected alarm per hundred. Keep fractional counts."
    )
    print("Your forecast works.\n")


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
print(w59.voucher_example(), w59.summary_voucher(result), sep="\\n\\n")
""",
    "repair": """
print(w59.summary_repair(result))
""",
    "broken": """
MORE = 1  # right totals with two lines that ring by mistake. Also try 4.

print(w59.with_false_alarms(rates, MORE))
""",
    "yours": """
mix = (0.9, 0.05, 0.05)  # customers with two, three and four things

print(w59.elsewhere(rates, mix=mix))
""",
}


if __name__ == "__main__":
    core.command(
        "W59",
        experiment,
        summary,
        draw,
        voucher=lambda: f"{voucher_example()}\n\n{summary_voucher(experiment(draws=0))}",
        repair=lambda: summary_repair(experiment(draws=0)),
        lengths=lambda: summary_lengths(experiment(draws=0)),
        wordings=wordings,
    )
