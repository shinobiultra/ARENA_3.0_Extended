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
    """The claim for each length, and how many of the wrong totals it looks at.

    With two lines, another order always has another last price, so nothing is left to compare.
    """
    home, found = bills.home(), {}
    seen = home.wrong & in_a_pair(home.wrong, home.bill)
    for n in (2, 3, 4):
        part, rows = home.take(home.lines == n), {}
        rows["wrong"] = part.wrong.sum().item()
        rows["tested"] = (seen & (home.lines == n)).sum().item() / rows["wrong"]
        rows["claim"] = on_its_own(part)
        if n > 2:
            rows["last price held fixed"] = held_fixed(part, last_price, with_rival_fixed)
        found[f"{n} lines"] = rows
    return found


def held_fixed(
    some: bills.Answers, rival: Rival, with_rival_fixed: WithRivalFixed = with_rival_fixed
) -> dict:
    """The claim, with one rival held fixed."""
    value = rival_values(rival, some)
    return verdict(with_rival_fixed(some.doubt, some.wrong, some.bill, value))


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
    "average": "An average can hide a lot. Show me every length, and how many of Qwen's mistakes "
    "your test looks at. It needs a bill that Qwen gets right in some other order.",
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
    if name == "better adder":
        return {who: judged_by(who) for who in ("Qwen3, which adds better",)}
    return same_question() if name == "same question" else by_length(with_rival_fixed)


def table(rows: dict[str, dict]) -> str:
    return "\n".join(f"{name:<34}{say(found)}" for name, found in rows.items())


def table_by_length(rows: dict[str, dict]) -> str:
    def short(found: dict | None) -> str:
        if not found or "score" not in found:
            return ""
        low, high = (100 * value for value in found["interval"])
        return f"{100 * found['score']:.0f} ({low:.0f} to {high:.0f})"

    lines = [("", "wrong totals", "tested", "the claim", "last price held fixed")]
    for name, row in rows.items():
        fixed = short(row.get("last price held fixed"))
        share = f"{100 * row['tested']:.0f}%"
        lines.append((name, f"{row['wrong']:,}", share, short(row["claim"]), fixed))
    return core.table(lines, (9, 13, 9, 17, 24))


def show(name: str, with_rival_fixed: WithRivalFixed = with_rival_fixed) -> str:
    """One round, the way the notebook prints it."""
    found = attack(name, with_rival_fixed)
    text = table_by_length(found) if name == "average" else table(found)
    if name == "stranger":
        share = 100 * adds_right(bills.stored()["others"]["smaller adds"])
        text += f"\n\nSmolLM2 itself gets {share:.0f}% of these bills right."
    return f"“{ROUNDS[name]}”\n\n{text}"


def one_pair_each(some: bills.Answers) -> Tensor:
    """For each bill with both kinds: the first total that is right and the first that is wrong."""
    both = in_a_pair(some.wrong, some.bill)
    return torch.stack(
        [
            torch.stack(
                [((some.bill == one) & side).nonzero()[0, 0] for side in (~some.wrong, some.wrong)]
            )
            for one in some.bill[both].unique()
        ]
    )


def counterexample(some: bills.Answers, pairs: Tensor) -> tuple[int, int]:
    """Among these pairs, the wrong total Qwen was surest of, though it doubts the right one more."""
    right, wrong = some.doubt[pairs].T
    worst = pairs[torch.where(wrong < right, wrong, torch.inf).argmin()]
    return worst[0].item(), worst[1].item()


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
    """Five ways to get one total for each of the new bills, and how often it is right."""
    some = bills.fresh()
    found: dict[str, list[float]] = {}
    for one in some.bill.unique():
        part = some.take(some.bill == one)
        prices = [[price for _, price in lines] for lines in part.asked]
        falling = [i for i, row in enumerate(prices) if row == sorted(row, reverse=True)]
        totals, times = part.said.unique(return_counts=True)
        tied = torch.isin(part.said, totals[times == times.max()])  # often more than one total
        right = (~part.wrong).float()
        for name, share in {
            "one order, on average": right.mean(),
            "one order, all prices from large to small": right[falling[:1]].sum(),
            "six orders, the total it doubts least": right[part.doubt.argmin()],
            "six orders, the most common total": right[tied].mean(),
            "... and in a tie, the one it doubts least": right[
                torch.where(tied, part.doubt, torch.inf).argmin()
            ],
        }.items():
            found.setdefault(name, []).append(share.item())
    return {
        name: [sum(shares) / len(shares), *core.interval(torch.tensor(shares))]
        for name, shares in found.items()
    }


def summary_use(result: dict[str, list[float]]) -> str:
    rows = [("One total for each of 400 new bills", "right", "95% interval")]
    for name, (mean, *ends) in result.items():
        spread = " to ".join(f"{100 * end:.0f}%" for end in ends)
        rows.append((name, f"{100 * mean:.0f}%", spread))
    return core.table(rows, (44, 7, 15))


def experiment(with_rival_fixed: WithRivalFixed = with_rival_fixed) -> dict:
    """The claim that is left, on bills that we asked after we had written it down."""
    home, new = bills.home(), bills.fresh()
    three, pairs = home.take(home.lines == 3), one_pair_each(new)
    right, wrong = counterexample(new, pairs)
    return {
        "new bills": len(new.bill.unique()),
        "claim": on_its_own(new),
        "last price held fixed": held_fixed(new, last_price, with_rival_fixed),
        "at home": on_its_own(three),
        "at home, last price held fixed": held_fixed(three, last_price, with_rival_fixed),
        "attacks": {name: attack(name, with_rival_fixed) for name in ROUNDS},
        "dots": new.doubt[pairs].tolist(),
        "counterexample": {
            "wrong": new.show(wrong),
            "right": new.show(right),
            "doubt": new.doubt[[right, wrong]].tolist(),
        },
    }


def summary(result: dict) -> str:
    """The claim on new bills, and its strongest counterexample."""
    found = result["counterexample"]
    rows = {
        f"{result['new bills']} new bills": result["claim"],
        "... with the last price held fixed": result["last price held fixed"],
        "at home, three lines": result["at home"],
        "... with the last price held fixed ": result["at home, last price held fixed"],
    }
    lines = "\n".join(f"{name:<37}{say(row)}" for name, row in rows.items())
    return f"{lines}\n\nThe strongest counterexample:\n\n{found['wrong']}\n\n{found['right']}"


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
    return core.titled(figure, "One dot per new bill, right in one order and wrong in another")


def check(function: WithRivalFixed) -> None:
    doubt = torch.tensor([3.0, 1, 2, 4, 1, 5, 2, 2, 8, 1, 4, 1, 2, 3, 1, 2])
    wrong = torch.tensor([1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0]).bool()
    bill = torch.tensor([4, 4, 4, 4, 7, 7, 2, 2, 9, 9, 5, 5, 5, 5, 5, 5])
    rival = torch.tensor([0.0, 1, 0, 1, 5, 5, 3, 3, 6, 7, 8, 8, 8, 8, 9, 9])
    found = torch.as_tensor(function(doubt, wrong, bill, rival)).float()
    assert found.ndim == 1 and len(found) > 1, "Return one share per bill."
    assert not found.isnan().any(), "Leave out bills that have no pair to compare."
    got = sorted(round(x, 3) for x in found.tolist())
    assert len(got) != 5, (
        "On one of these bills, the right and the wrong total never have the same rival value. "
        "Leave it out."
    )
    assert len(got) == 4, (
        f"Four of these five bills have a fair pair, but you returned {len(got)} shares. Both "
        "totals of a pair have to come from the same bill."
    )
    assert got != [0, 0, 0.75, 1] and got != [0, 0.75, 1, 1], (
        "Count a tie in the doubts as half a win."
    )
    assert got != [0, 0.5, 0.5, 1], (
        "One bill has three fair pairs with one rival value and one pair with another. That's "
        "four pairs, and each counts the same."
    )
    assert got == [0, 0.5, 0.75, 1], (
        f"These four bills give 0, 0.5, 0.75 and 1. You returned {got}."
    )
    alone = function(doubt, wrong, bill, torch.zeros(len(bill)))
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
show(w60, w60.experiment(with_rival_fixed))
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
