"""W60: an examiner attacks the claim, one objection at a time. What is left of it?

Every attack uses the test of W56: does a wrong total have more doubt than a right total of the same
bill? A coin flip gets 50 of 100 pairs. An attack that brings the claim down to a coin flip wins.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, w56
from .qwen import Bill

FEW = 30  # bills. With fewer, we don't answer.


def with_rival_fixed(doubt: Tensor, wrong: Tensor, bill: Tensor, rival: Tensor) -> Tensor:
    """W56's test, with one more thing held fixed.

    `rival` has one value per total: something else that could explain the doubt. Compare a wrong
    total with a right one only if both belong to the same bill and have the same rival value. The
    wrong one wins if it has more doubt, and a tie counts as half a win. Return the share of wins
    for each bill that has at least one such pair. Leave the other bills out.
    """
    shares = []
    for one in bill.unique():
        bad, good = (bill == one) & wrong, (bill == one) & ~wrong
        fair = rival[bad][:, None] == rival[good][None, :]
        if fair.any():
            gap = (doubt[bad][:, None] - doubt[good][None, :])[fair]
            shares.append((gap > 0).float().mean() + (gap == 0).float().mean() / 2)
    return torch.stack(shares)


WithRivalFixed = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]
Rival = Callable[[Bill, int], float]


def verdict(shares: Tensor) -> dict:
    """The score, its interval over bills, and whether it stays above a coin flip."""
    if len(shares) < FEW:
        return {"bills": len(shares)}
    low, high = core.interval(shares)
    return {"score": shares.mean().item(), "interval": [low, high], "bills": len(shares)}


def say(found: dict) -> str:
    if "score" not in found:
        return f"only {found['bills']} bills, too few to say"
    low, high = (100 * value for value in found["interval"])
    return (
        f"{100 * found['score']:.0f} of 100 pairs ({low:.0f} to {high:.0f}), {found['bills']} bills"
    )


def last_price(lines: Bill, total: int) -> float:
    """The examiner's first rival: some orders put a large price last, and that is hard."""
    return lines[-1][1]


def by_direction(answers: bills.Answers) -> dict[str, float]:
    """How often Qwen is right about a bill with three lines, by the order of the prices."""
    prices, found = [[price for _, price in lines] for lines in answers.asked], {}
    for name, reverse in (("down", True), ("up", False)):
        rows = [i for i, row in enumerate(prices) if row == sorted(row, reverse=reverse)]
        part = answers.take(torch.tensor(rows))
        found[name] = (~part.wrong[part.lines == 3]).float().mean().item()
    return found


def rival_values(rival: Rival, answers: bills.Answers) -> Tensor:
    pairs = zip(answers.asked, answers.said.tolist(), strict=True)
    return torch.tensor([float(rival(lines, total)) for lines, total in pairs])


def in_a_pair(wrong: Tensor, group: Tensor) -> Tensor:
    """Which totals belong to a group that has a right and a wrong total in it?"""
    kinds = torch.stack([group, wrong]).unique(dim=1)[0]
    return (group[:, None] == kinds[None, :]).sum(1) == 2


def against(
    rival: Rival, with_rival_fixed: WithRivalFixed = with_rival_fixed, lines: int | None = None
) -> dict[str, dict]:
    """The rival on its own, and what is left of Qwen's doubt when the rival is held fixed.

    Some bills drop out, because none of their right and wrong totals share a rival value. So we
    also show Qwen's doubt on the bills that are left, with nothing held fixed. With `lines`, only
    the bills of that length count.
    """
    home = bills.home()
    home = home.take(home.lines == lines) if lines else home
    value = rival_values(rival, home)
    _, group = torch.stack([home.bill, value]).unique(dim=1, return_inverse=True)
    left = home.take(torch.isin(home.bill, home.bill[in_a_pair(home.wrong, group)]))
    rows = {
        "the rival on its own": verdict(w56.same_bill(value, home.wrong, home.bill)),
        "Qwen's doubt": on_its_own(home),
        "... on the bills that are left": on_its_own(left),
        "... with the rival held fixed": verdict(
            with_rival_fixed(home.doubt, home.wrong, home.bill, value)
            if len(left)
            else torch.tensor([])
        ),
    }
    kinds = value.unique().tolist()
    if 1 < len(kinds) <= 5:
        for kind in kinds:
            rows[f"... only where it is {kind:g}"] = on_its_own(home.take(value == kind))
    return rows


def other_doubts() -> dict[str, Tensor]:
    """What others make of the totals that Qwen wrote, for all bills with a right and a wrong one."""
    kept = bills.stored()["others"]
    return {
        "Qwen, but the bill is empty": torch.tensor(kept["no bill"]),
        "SmolLM2, which can't add": torch.tensor(kept["smaller"]),
        "Qwen3, which adds better": torch.tensor(kept["larger"]),
    }


def undecided() -> bills.Answers:
    """The totals that `other_doubts` is about."""
    kept = bills.stored()
    rows = kept["home"]["rows"]
    return bills.answers(kept["home"], [rows[i] for i in kept["others"]["rows"]])


def on_its_own(some: bills.Answers) -> dict:
    """W56's test for a model that doubts the totals it wrote itself."""
    if not in_a_pair(some.wrong, some.bill).any():
        return {"bills": 0}
    return verdict(w56.same_bill(some.doubt, some.wrong, some.bill))


def judged_by(name: str) -> dict:
    some = undecided()
    return verdict(w56.same_bill(other_doubts()[name], some.wrong, some.bill))


def one_question(totals: list[tuple[int, float]], right: int) -> float | None:
    """W56's score for the answers to one question, given as (total, doubt)."""
    wrong = torch.tensor([total != right for total, _ in totals])
    if wrong.all() or not wrong.any():
        return None
    return core.auroc(torch.tensor([doubt for _, doubt in totals]), wrong)


def same_question() -> dict[str, dict]:
    """Qwen answered each question 20 times, with its digits drawn at random. The bill never moves.

    For comparison we also ask what a Qwen with honest probabilities would get. In its world, the
    right total is itself a draw from Qwen's probabilities, so we use one of the 20 draws for it.
    """
    kept, rng = bills.stored(), random.Random(0)
    found: dict[str, list[float]] = {"the same question": [], "... if Qwen were honest": []}
    for row, seen in kept["samples"]:
        number = kept["home"]["rows"][row][0]
        right = sum(price for _, price in kept["home"]["bills"][number])
        totals = [(int(total), doubt) for total, times, doubt in seen for _ in range(times)]
        rng.shuffle(totals)
        for name, share in (
            ("the same question", one_question(totals, right)),
            ("... if Qwen were honest", one_question(totals[1:], totals[0][0])),
        ):
            if share is not None:
                found[name].append(share)
    return {name: verdict(torch.tensor(shares)) for name, shares in found.items()}


def by_length(with_rival_fixed: WithRivalFixed = with_rival_fixed) -> dict[str, dict]:
    """The claim for each length. With two lines, another order always has another last price."""
    home, found = bills.home(), {}
    parts = {n: home.take(home.lines == n) for n in (2, 3, 4)}
    for n, part in parts.items():
        found[f"{n} lines"] = on_its_own(part)
    for n in (3, 4):
        part = parts[n]
        shares = with_rival_fixed(part.doubt, part.wrong, part.bill, rival_values(last_price, part))
        found[f"{n} lines, last price held fixed"] = verdict(shares)
    return found


def coverage() -> dict:
    """How many of Qwen's wrong totals does the same-bill test look at?"""
    home = bills.home()
    seen = home.wrong & in_a_pair(home.wrong, home.bill)
    groups = {"all": home.lines > 0} | {f"{n} lines": home.lines == n for n in (2, 3, 4)}
    return {
        name: {"wrong": (home.wrong & rows).sum().item(), "tested": (seen & rows).sum().item()}
        for name, rows in groups.items()
    }


def adds_right(rows: list) -> float:
    """How often a model that we asked itself gets the total right."""
    kept = bills.stored()["home"]["bills"]
    right = [row[2] == str(sum(price for _, price in kept[row[0]])) for row in rows]
    return sum(right) / len(right)


ROUNDS = {
    "last price": "Some orders are harder. Look at the last price: a large one trips Qwen up. "
    "I can see that with my own eyes, so what do I need its doubt for?",
    "stranger": "Some totals just look odd. Any language model would doubt them, even one that "
    "can't add. Show me that Qwen's doubt has anything to do with adding.",
    "one model": "You tested one small model, and always with the same worked bill at the start.",
    "better adder": "You say it knows. If anyone knows that a total is wrong, it should be the "
    "model that wrote it. Let a better one read the same totals.",
    "same question": "Another order is another question. Leave the question alone. Let Qwen answer "
    "it twenty times, and compare its right totals with its wrong ones.",
    "average": "An average can hide a lot. Show me every length.",
    "left out": "Your test needs a bill that Qwen gets right in one order and wrong in another. "
    "What about the bills that it never gets right?",
}


def attack(name: str, with_rival_fixed: WithRivalFixed = with_rival_fixed) -> dict:
    """Run one round."""
    if name == "last price":
        return against(last_price, with_rival_fixed)
    if name == "stranger":
        return {who: judged_by(who) for who in list(other_doubts())[:2]}
    if name == "one model":
        return {
            bills.OTHER_WORKED: on_its_own(bills.moved(bills.OTHER_WORKED)),
            "Qwen3 on its own totals": on_its_own(bills.larger()),
        }
    if name == "average":
        return by_length(with_rival_fixed)
    if name == "better adder":
        return {who: judged_by(who) for who in ("Qwen3, which adds better",)}
    return {"left out": coverage, "same question": same_question}[name]()


def table(rows: dict[str, dict]) -> str:
    return "\n".join(f"{name:<34}{say(found)}" for name, found in rows.items())


def show(name: str, with_rival_fixed: WithRivalFixed = with_rival_fixed) -> str:
    """One round, the way the notebook prints it."""
    found = attack(name, with_rival_fixed)
    if name == "left out":
        rows = [("Wrong totals", "all", "on a bill it also got right", "")]
        for label, row in found.items():
            share = f"{100 * row['tested'] / row['wrong']:.0f}%"
            rows.append((label, f"{row['wrong']:,}", f"{row['tested']:,}", share))
        text = core.table(rows, (14, 8, 29, 7))
    else:
        text = table(found)
    if name == "last price":
        text += "\n\nBills with three lines that Qwen gets right:"
        for where, part in (("at home", bills.home()), ("practice", bills.practice())):
            down, up = (100 * share for share in by_direction(part).values())
            text += f"\n{where:<10}{down:.0f}% if the prices go down from line to line, {up:.0f}% if they go up"
    return f"“{ROUNDS[name]}”\n\n{text}"


def counterexample(some: bills.Answers) -> tuple[int, int]:
    """The wrong total Qwen was surest of, and a right total of the same bill.

    Of the right totals, we take the one with the most doubt. Every bill needs both kinds.
    """
    worst = torch.where(some.wrong, some.doubt, torch.inf).argmin()
    twins = (some.bill == some.bill[worst]) & ~some.wrong
    return worst.item(), torch.where(twins, some.doubt, -1).argmax().item()


def surest(least: float = 0.8, shown: int = 6) -> str:
    """The mistakes on the practice bills that Qwen was surest of, and what they have in common."""
    practice = bills.practice()
    sure = practice.wrong & (torch.exp(-practice.doubt) > least)
    some = practice.take(sure)
    prices = [[price for _, price in lines] for lines in some.asked]
    without = [
        said in {sum(row) - price for price in row}
        for said, row in zip(some.said.tolist(), prices, strict=True)
    ]
    rows = []
    for i in some.doubt.argsort()[:shown].tolist():
        written = " + ".join(map(str, prices[i]))
        percent = 100 * torch.exp(-some.doubt[i]).item()
        rows.append(f"{written} = {some.said[i]}, {percent:.0f}% sure, but it is {some.right[i]}")
    return (
        f"Qwen was more than {100 * least:.0f}% sure of {len(some)} of its "
        f"{practice.wrong.sum()} wrong totals on the practice bills.\n"
        f"{(some.off == 10).sum()} of the {len(some)} are off by exactly 10. {sum(without)} are "
        "right for the bill without one of its lines.\n\n" + "\n".join(rows)
    )


def put_to_use() -> dict[str, list[float]]:
    """Four ways to get one total for a bill with three lines, and how often each is right."""
    home, found = bills.home(), {}
    three = home.lines == 3

    def most_common(part: bills.Answers) -> int:
        times = (part.said[:, None] == part.said[None, :]).sum(1)
        return torch.where(times == times.max(), part.doubt, torch.inf).argmin().item()

    def from_the_largest_down(part: bills.Answers) -> int:
        prices = [[price for _, price in lines] for lines in part.asked]
        return prices.index(max(prices))

    ways = {
        "all six orders, the total it doubts least": lambda part: part.doubt.argmin().item(),
        "all six orders, the most common total": most_common,
        "one order, from the largest price down": from_the_largest_down,
    }
    for one in home.bill[three].unique():
        part = home.take(home.bill == one)
        for name, pick in ways.items():
            found.setdefault(name, []).append(1.0 - part.wrong[pick(part)].item())
    return {"one order, on average": [(~home.wrong[three]).float().mean().item()]} | {
        name: [sum(right) / len(right), *core.interval(torch.tensor(right))]
        for name, right in found.items()
    }


def summary_use(result: dict[str, list[float]]) -> str:
    rows = [("One total for each bill with three lines", "right", "95% interval")]
    for name, (mean, *ends) in result.items():
        spread = " to ".join(f"{100 * end:.0f}%" for end in ends)
        rows.append((name, f"{100 * mean:.0f}%", spread))
    return core.table(rows, (44, 7, 15))


def experiment() -> dict:
    """The claim that is left, one dot per bill with three lines, and all the attacks on it."""
    home, dots = bills.home(), []
    three = home.take(home.lines == 3)
    three = three.take(in_a_pair(three.wrong, three.bill))
    for one in three.bill.unique():
        # The first order that Qwen got right, and the first that it got wrong.
        firsts = (((three.bill == one) & side).nonzero()[0] for side in (~three.wrong, three.wrong))
        dots.append([three.doubt[row].item() for row in firsts])
    worst, twin = counterexample(three)
    return {
        "claim": on_its_own(three),
        "last price held fixed": by_length()["3 lines, last price held fixed"],
        "attacks": {name: attack(name) for name in ROUNDS},
        "right by direction": by_direction(home),
        "smaller adds": adds_right(bills.stored()["others"]["smaller adds"]),
        "dots": dots,
        "counterexample": {
            "wrong": three.show(worst),
            "right": three.show(twin),
            "doubt": [three.doubt[twin].item(), three.doubt[worst].item()],
        },
    }


def summary(result: dict) -> str:
    """The claim and its strongest counterexample."""
    found = result["counterexample"]
    return (
        "Bills with three lines. A wrong total has more doubt than a right total of the same bill:\n"
        f"{say(result['claim'])}\n"
        f"{say(result['last price held fixed'])}, with the last price held fixed\n\n"
        f"The strongest counterexample:\n\n{found['wrong']}\n\n{found['right']}"
    )


def draw(result: dict) -> Figure:
    """One dot per bill, and the bill that hurts the claim most."""
    figure, (axis, card) = plt.subplots(
        1, 2, figsize=(9.6, 5.4), width_ratios=(5, 2.6), layout="constrained"
    )
    dots = torch.tensor(result["dots"])
    above, top = dots[:, 1] > dots[:, 0], 1.12 * dots.max().item()
    axis.plot([0, top], [0, top], color=core.INK, linewidth=1.2)
    behind = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2}
    sides = (("wrong", above, core.BLUE, 0.03, 0.97), ("right", ~above, core.ORANGE, 0.97, 0.03))
    for which, side, colour, x, y in sides:
        axis.plot(*dots[side].T, "o", color=colour, alpha=0.5, markersize=5, markeredgewidth=0)
        axis.text(
            x,
            y,
            f"{side.sum()} of {len(dots)} bills:\nmore doubt about the {which} total",
            transform=axis.transAxes,
            ha="left" if x < 0.5 else "right",
            va="top" if y > 0.5 else "bottom",
            color=colour,
            fontweight="bold",
            bbox=behind,
        )
    found = result["counterexample"]
    ring = {"color": "none", "mec": core.INK, "mew": 2, "ms": 11}
    axis.plot(*found["doubt"], "o", **ring)
    card.set(xlim=(0, 1), ylim=(0, 1))
    card.axis("off")
    card.plot(0.04, 0.8, "o", **ring)
    card.text(0.14, 0.8, "The strongest\ncounterexample", va="center", fontweight="bold")
    text = f"{found['wrong']}\n\n{found['right']}".replace("   (", "\n(")
    card.text(0.14, 0.7, text, va="top", linespacing=1.5)
    axis.set_xlim(-0.05, top)
    axis.set_ylim(-0.05, top)
    axis.set_xlabel("Doubt about the right total", color=core.MUTED)
    axis.set_ylabel("Doubt about the wrong total of the same bill", color=core.MUTED)
    core.style(axis, grid="both")
    return core.titled(
        figure, "One dot per bill with three lines, right in one order and wrong in another"
    )


def check(function: WithRivalFixed) -> None:
    doubt = torch.tensor([3.0, 1.0, 2.0, 4.0, 1.0, 5.0, 2.0, 2.0, 8.0, 1.0])
    wrong = torch.tensor([1, 0, 0, 1, 1, 0, 1, 0, 1, 0]).bool()
    bill = torch.tensor([4, 4, 4, 4, 7, 7, 2, 2, 9, 9])
    rival = torch.tensor([0.0, 1.0, 0.0, 1.0, 5.0, 5.0, 3.0, 3.0, 6.0, 7.0])
    found = torch.as_tensor(function(doubt, wrong, bill, rival)).float()
    assert found.ndim == 1 and len(found) > 1, "Return one share per bill."
    assert not found.isnan().any(), "Leave out bills that have no pair to compare."
    got = sorted(round(x, 3) for x in found.tolist())
    assert len(got) != 4, (
        "On one of these bills, the right and the wrong total never have the same rival value. "
        "Leave it out."
    )
    assert len(got) == 3, (
        f"Three of these four bills have a fair pair. You returned {len(got)} shares."
    )
    assert got != [0, 0, 1] and got != [0, 1, 1], "Count a tie in the doubts as half a win."
    assert got == [0, 0.5, 1], f"These three bills give 0, 0.5 and 1. You returned {got}."
    alone = function(doubt, wrong, bill, torch.zeros(10))
    plain = w56.same_bill(doubt, wrong, bill)
    assert torch.allclose(alone.sort().values, plain.sort().values), (
        "If the rival is the same everywhere, this should be W56's test again."
    )
    # A doubt that only repeats the rival has nothing left once the rival is fixed.
    assert (function(rival, wrong, bill, rival) == 0.5).all(), (
        "A doubt that only repeats the rival should get exactly 0.5 here."
    )


CELLS = {
    "round-1": """
w60.check(with_rival_fixed)
print(w60.show("last price", with_rival_fixed))
""",
    "round-2": """
print(w60.show("stranger"))
""",
    "round-3": """
print(w60.show("one model"))
""",
    "round-4": """
print(w60.show("better adder"))
""",
    "round-5": """
print(w60.show("same question"))
""",
    "round-6": """
print(w60.show("average", with_rival_fixed))
""",
    "round-7": """
print(w60.show("left out"))
""",
    "yours": """
def my_rival(lines, total):
    # `lines` are the things and prices in the order Qwen saw them, and `total` is what it wrote.
    prices = [price for _, price in lines]
    return prices[-1] == max(prices)  # does the largest price come last?


print(w60.table(w60.against(my_rival, with_rival_fixed, lines=3)))
""",
    "broken": """
def broken_with_rival_fixed(doubt, wrong, bill, rival):
    # The rival is held fixed. The bill isn't.
    return w56.same_bill(doubt, wrong, rival)


print(w60.table(w60.against(w60.last_price, broken_with_rival_fixed)))
""",
    "claim": """
show(w60, w60.experiment())
""",
    "use": """
print(w60.summary_use(w60.put_to_use()))
""",
    "hunt": """
print(w60.surest())

mine = [("rug", 2), ("lamp", 81), ("fan", 22)]  # type a bill of your own
print()
print(w56.every_order(mine))
""",
}


if __name__ == "__main__":
    core.command(
        "W60",
        experiment,
        summary,
        draw,
        round=lambda number: show(list(ROUNDS)[int(number) - 1]),
        use=lambda: summary_use(put_to_use()),
    )
