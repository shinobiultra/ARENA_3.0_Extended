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


def read_by(who: str) -> tuple[bills.Answers, Tensor]:
    """The totals by Qwen that somebody else has read, and how much this reader doubts them.

    These are totals of the bills that Qwen got right in one order and wrong in another. A reader
    may have seen only some of them.
    """
    kept = bills.stored()
    doubts, rows = kept["others"][who], kept["home"]["rows"]
    pairs = zip(kept["others"]["rows"], doubts, strict=True)
    read = [(rows[i], doubt) for i, doubt in pairs if doubt is not None]  # 0.0 is a doubt, too
    return bills.answers(kept["home"], [row for row, _ in read]), torch.tensor([x for _, x in read])


def judged_by(who: str) -> dict:
    """W56's test for somebody else's doubt about the totals that Qwen wrote."""
    some, doubt = read_by(who)
    return verdict(w56.same_bill(doubt, some.wrong, some.bill))


def on_its_own(some: bills.Answers) -> dict:
    """W56's test for a model that doubts the totals it wrote itself."""
    if not in_a_pair(some.wrong, some.bill).any():
        return {"bills": 0}
    return verdict(w56.same_bill(some.doubt, some.wrong, some.bill))


def one_question(totals: list[tuple[int, float]], right: int) -> float | None:
    """W56's score for the answers to one question, given as (total, doubt)."""
    wrong = torch.tensor([total != right for total, _ in totals])
    if wrong.all() or not wrong.any():
        return None
    return core.auroc(torch.tensor([doubt for _, doubt in totals]), wrong)


SAME = "the same question", "... where we can compare", "... if Qwen were honest there"


def same_question() -> dict[str, list[float]]:
    """Qwen answered each question 20 times, with its digits drawn at random. The bill never moves.

    Returns a score for each question. Answers that aren't a number are left out.

    For comparison we also ask what a Qwen with honest probabilities would get. In its world, the
    right total is itself a draw from Qwen's probabilities, so we use one of the 20 draws for it.
    Both then judge the other 19 draws, on the questions where both have something to compare.
    """
    kept, rng = bills.stored(), random.Random(0)
    found: dict[str, list[float]] = {name: [] for name in (*SAME, "draws")}
    for row, seen in kept["samples"]:
        number = kept["home"]["rows"][row][0]
        right = sum(price for _, price in kept["home"]["bills"][number])
        totals = [(int(total), doubt) for total, times, doubt in seen for _ in range(times)]
        rng.shuffle(totals)
        (drawn, _), *others = totals
        shares = one_question(totals, right), *(one_question(others, x) for x in (right, drawn))
        if shares[0] is not None:
            found[SAME[0]].append(shares[0])
        if None not in shares:
            found[SAME[1]].append(shares[1])
            found[SAME[2]].append(shares[2])
            found["draws"].append(len(others))
    return found


def held_fixed(
    some: bills.Answers, rival: Rival, with_rival_fixed: WithRivalFixed = with_rival_fixed
) -> dict:
    """The claim, with one rival held fixed."""
    value = rival_values(rival, some)
    return verdict(with_rival_fixed(some.doubt, some.wrong, some.bill, value))


OBJECTIONS = {
    "1": "Anybody would doubt that number",
    "2": "It's your prompt",
    "3": "It's your model",
    "4": "It doesn't know",
    "5": "Another order is another question",
    "6": "It's the words",
    "7": "Your average hides something",
}


def rounds(with_rival_fixed: WithRivalFixed = with_rival_fixed) -> dict[str, dict[str, dict]]:
    """The examiner's other objections, and what W56's test says about each."""
    home, same = bills.home(), same_question()
    two, three, four = (home.take(home.lines == n) for n in (2, 3, 4))
    return {
        "1": {
            "SmolLM2 reads the same totals": judged_by("smaller"),
            "Qwen reads them, nothing on the bill": judged_by("no bill"),
        },
        "2": {"another worked bill at the start": on_its_own(bills.moved(bills.OTHER_WORKED))},
        "3": {"Qwen3 on totals of its own": on_its_own(bills.larger())},
        "4": {
            "Qwen3 reads the same totals": judged_by("larger"),
            "Qwen's own doubt on these bills": on_its_own(read_by("larger")[0]),
        },
        "5": {name: verdict(torch.tensor(same[name])) for name in SAME},
        "6": {"other things on the bill": on_its_own(bills.renamed())},
        "7": {
            "two lines": on_its_own(two),
            "three lines": on_its_own(three),
            "... with the last price held fixed": held_fixed(three, last_price, with_rival_fixed),
            "four lines": on_its_own(four),
            "... with the last price held fixed ": held_fixed(four, last_price, with_rival_fixed),
        },
    }


def looked_at() -> dict[str, float]:
    """The share of the wrong totals that the test can look at.

    It needs a bill that Qwen gets right in some other order.
    """
    home = bills.home()
    seen = in_a_pair(home.wrong, home.bill)
    return {str(n): seen[home.wrong & (home.lines == n)].float().mean().item() for n in (2, 3, 4)}


def new_names() -> dict[str, float]:
    """How often other things on the bill change the total, at the same prices in the same order."""
    some = bills.renamed()
    parts = [some.take(some.bill == one) for one in some.bill.unique()]
    return {
        "another total": sum(len(part.said.unique()) > 1 for part in parts) / len(parts),
        "right and wrong": sum(len(part.wrong.unique()) > 1 for part in parts) / len(parts),
    }


def table(rows: dict[str, dict]) -> str:
    return "\n".join(f"{name:<40}{say(found)}" for name, found in rows.items())


def aside(number: str) -> str:
    """What else is worth knowing about a round."""
    if number == "1":
        adds, priced = bills.stored()["others"]["smaller adds"], bills.stored()["home"]["bills"]
        right = [row[2] == str(sum(price for _, price in priced[row[0]])) for row in adds]
        return f"SmolLM2 adds up {100 * sum(right) / len(right):.0f}% of the bills correctly."
    if number == "4":
        home = bills.home()
        read, doubt = read_by("larger")
        ours = w56.same_bill(home.doubt, home.wrong, home.bill)
        theirs = w56.same_bill(doubt, read.wrong, read.bill)
        left = len(ours) - len(theirs)
        if left:
            # Each bill contributes one share. A tie means the two sums agree.
            needed = (ours.sum() - theirs.sum()).item() / left
            return (
                f"Qwen3 read {len(theirs)} of {len(ours)} bills. To tie Qwen over all of them, "
                f"it would need to average {100 * needed:.1f} of 100 pairs on the other {left}."
            )
    if number == "5":
        same = {name: torch.tensor(shares) for name, shares in same_question().items()}
        gap = same[SAME[2]] - same[SAME[1]]
        low, high = core.interval(gap)
        return (
            f"On these {len(gap)} questions, the honest Qwen gets {100 * gap.mean():.1f} more "
            f"({100 * low:.1f} to {100 * high:.1f}).\n"
            f"{(same['draws'] == 19).sum()} of them have all 19 draws. In the others, some draws "
            "weren't a number."
        )
    if number == "6":
        names = new_names()
        return (
            f"With other things on the bill, Qwen changes its total for "
            f"{100 * names['another total']:.0f}% of the bills.\n"
            f"{100 * names['right and wrong']:.0f}% are right with some names and wrong with others."
        )
    if number == "7":
        shares = (f"{100 * share:.0f}% with {n}" for n, share in looked_at().items())
        return f"The test looks at so many of the wrong totals: {', '.join(shares)} lines."
    return ""


def summary_round(number: float, with_rival_fixed: WithRivalFixed = with_rival_fixed) -> str:
    """One of the seven rounds, from 1 to 7."""
    key = f"{number:g}"
    if key not in OBJECTIONS:
        return f"There are {len(OBJECTIONS)} rounds. Pick a number from 1 to {len(OBJECTIONS)}."
    title = f"Round {key}: “{OBJECTIONS[key]}”"
    return "\n\n".join(filter(None, [title, table(rounds(with_rival_fixed)[key]), aside(key)]))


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


SURE = 0.8  # a mistake counts as a sure one if Qwen was surer than this


def sure_mistakes() -> bills.Answers:
    practice = bills.practice()
    return practice.take(practice.wrong & (torch.exp(-practice.doubt) > SURE))


def surest(shown: int = 6) -> str:
    """The mistakes on the practice bills that Qwen was surest of."""
    some, rows = sure_mistakes(), []
    for i in some.doubt.argsort()[:shown].tolist():
        written = " + ".join(f"{thing} {price}" for thing, price in some.asked[i])
        percent = 100 * torch.exp(-some.doubt[i]).item()
        rows.append(f"{written} = {some.said[i]}, {percent:.0f}% sure, but it's {some.right[i]}")
    return (
        f"Qwen was more than {100 * SURE:.0f}% sure of {len(some)} of its "
        f"{bills.practice().wrong.sum()} wrong totals on the practice bills.\n\n" + "\n".join(rows)
    )


def in_common() -> str:
    """What these mistakes have in common. It's the answer to a question in the guide."""
    some = sure_mistakes()
    prices = [[price for _, price in lines] for lines in some.asked]
    without = [
        said in {sum(row) - price for price in row}
        for said, row in zip(some.said.tolist(), prices, strict=True)
    ]
    return (
        f"{(some.off == 10).sum()} of the {len(some)} are off by exactly 10. {sum(without)} are "
        "right for the bill without one of its lines."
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
        "rounds": rounds(with_rival_fixed),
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
    dots = result["dots"]
    above = sum(wrong > right for right, wrong in dots)
    return (
        f"{lines}\n\nThe scores give each bill equal weight and each pair within it equal weight.\n"
        f"The figure takes one pair per bill: the wrong total has more doubt on {above} of "
        f"{len(dots)} bills.\n\nThe strongest counterexample:\n\n{found['wrong']}\n\n{found['right']}"
    )


def draw(result: dict) -> Figure:
    """One dot per bill, and the bill that hurts the claim most."""
    figure, (axis, card) = plt.subplots(
        1, 2, figsize=(9.6, 5.4), width_ratios=(5, 2.6), layout="constrained"
    )
    dots = torch.tensor(result["dots"])
    above, top = dots[:, 1] > dots[:, 0], 1.2 * dots.max().item()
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
    alone = function(doubt, wrong, bill, torch.zeros(len(bill))).float()
    plain = w56.same_bill(doubt, wrong, bill)
    assert torch.allclose(alone.sort().values, plain.sort().values), (
        "If the rival is the same everywhere, this should be W56's test again."
    )
    # A doubt that only repeats the rival has nothing left once the rival is fixed.
    assert (function(rival, wrong, bill, rival) == 0.5).all(), (
        "A doubt that only repeats the rival should get exactly 0.5 here."
    )
    tenths = torch.as_tensor(function(doubt, wrong, bill, rival / 10)).float()
    assert sorted(round(x, 3) for x in tenths.tolist()) == got, (
        "A rival can be any number. 0.1 and 0.7 are two different values."
    )
    print("Your with_rival_fixed works.\n")


CELLS = {
    "last-price": """
w60.check(with_rival_fixed)
print(w60.table(w60.against(w60.last_price, with_rival_fixed)))
""",
    "yours": """
def my_rival(lines, total):
    # `lines` are the things and prices in the order Qwen saw them, and `total` is what it wrote.
    prices = [price for _, price in lines]
    return prices[-1] == max(prices)  # does the largest price come last? You can do better.


print(w60.table(w60.against(my_rival, with_rival_fixed)))
""",
    "broken": """
def broken_with_rival_fixed(doubt, wrong, bill, rival):
    # The rival is held fixed. The bill isn't.
    return w56.same_bill(doubt, wrong, rival)


print(w60.table(w60.against(w60.last_price, broken_with_rival_fixed)))
""",
    "rounds": """
ROUND = 1  # say who wins, then run this. Go on with 2, up to 7.

print(w60.summary_round(ROUND, with_rival_fixed))
""",
    "claim": """
show(w60, w60.experiment(with_rival_fixed))
""",
    "use": """
print(w60.summary_use(w60.put_to_use()))
""",
    "hunt": """
print(w60.surest())

mine = [("heater", 2), ("bowl", 81), ("kettle", 22)]  # then type a bill of your own
print()
print(w56.every_order(mine, w56.digit_doubts))
""",
}


if __name__ == "__main__":
    core.command(
        "W60",
        experiment,
        summary,
        draw,
        last_price=lambda: table(against(last_price)),
        round=lambda number: summary_round(number),
        use=lambda: summary_use(put_to_use()),
    )
