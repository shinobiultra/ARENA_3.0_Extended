"""W58: a judge with rounder weights. Which test tells you that it broke?

W57's alarm needs Qwen's doubt, and so it needs all of Qwen in memory. We store every weight with
fewer bits, let the rounded Qwen judge the same totals, and keep the old cut-off.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, qwen

CHECKS = 20  # of every 100 bills
TRIED = (8, 6, 4)
FULL = 32
EASY, HARD = "a random digit", "as far off"  # two ways to plant a mistake


def round_weights(weight: Tensor, bits: int) -> Tensor:
    """Round a weight matrix so that each weight fits into `bits` bits.

    With `bits` bits you can count from -m to m, where m = 2 ** (bits - 1) - 1. Give every row its
    own step size, so that its largest weight, positive or negative, becomes m or -m steps. Round
    each weight to a whole number of steps, and return it in its old units.
    """
    most = 2 ** (bits - 1) - 1
    step = weight.abs().amax(dim=1, keepdim=True) / most
    return (weight / step).round() * step


RoundWeights = Callable[[Tensor, int], Tensor]


class Rounded:
    """Round the model's weights inside a `with` block. The old weights come back afterwards.

    This changes every matrix inside the 24 blocks. The table of words stays as it is.
    """

    def __init__(self, round_weights: RoundWeights, bits: int) -> None:
        self.round_weights, self.bits = round_weights, bits

    def __enter__(self) -> None:
        _, model = qwen.load()
        self.layers = [
            layer
            for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.Linear) and name != "lm_head"
        ]
        # The checkpoint comes in 16 bits, so a copy in 16 bits loses nothing.
        self.full = [layer.weight.to("cpu", torch.bfloat16, copy=True) for layer in self.layers]
        for layer in self.layers:
            layer.weight.copy_(self.round_weights(layer.weight, self.bits))

    def __exit__(self, *_error) -> None:
        for layer, weight in zip(self.layers, self.full, strict=True):
            layer.weight.copy_(weight)


def bill_of(row: int) -> qwen.Bill:
    """The lines behind an answer at home, in the order that Qwen saw."""
    kept = bills.stored()["home"]
    number, order = kept["rows"][row][:2]
    return [tuple(kept["bills"][number][int(j)]) for j in order]


@dataclass(frozen=True)
class Totals:
    """Totals that a judge reads, each written under a bill at home."""

    rows: tuple[int, ...]  # which answer at home the bill belongs to
    said: tuple[str, ...]
    doubts: dict[str, Tensor]  # how much each judge doubted them in our own runs

    def __len__(self) -> int:
        return len(self.rows)

    @classmethod
    def stored(cls, kind: str) -> Totals:
        """All our totals of one kind. We leave out the few replies that aren't a number."""
        kept = bills.stored()["judges"]
        rows, said = zip(*kept["work"][kind], strict=True)
        doubts = {name: torch.tensor(found[kind]) for name, found in kept["doubt"].items()}
        return cls(rows, said, doubts).take([i for i, x in enumerate(said) if x.isdigit()])

    def take(self, picks: Sequence[int]) -> Totals:
        doubts = {name: found[list(picks)] for name, found in self.doubts.items()}
        return Totals(
            tuple(self.rows[i] for i in picks), tuple(self.said[i] for i in picks), doubts
        )

    def on_the_bills_of(self, others: Totals) -> Totals:
        """Only those that stand under the same bills, in the same order, as some others."""
        return self.take([i for i, row in enumerate(self.rows) if row in set(others.rows)])

    @cached_property
    def off(self) -> Tensor:
        """By how many euros each of them is wrong."""
        right = [sum(price for _, price in bill_of(row)) for row in self.rows]
        return torch.tensor([abs(int(x) - y) for x, y in zip(self.said, right, strict=True)])

    @cached_property
    def impossible(self) -> Tensor:
        """No price is above 99, so a total above 99 for each line can't be right."""
        most = [bills.TOP * len(bill_of(row)) for row in self.rows]
        return torch.tensor([int(x) > y for x, y in zip(self.said, most, strict=True)])

    def judged(self) -> Tensor:
        """How much the model in memory, rounded or not, doubts them now."""
        texts = [qwen.prompt(bill_of(row)) for row in self.rows]
        return torch.tensor([-sum(logs) for logs in qwen.judge(texts, self.said, batch=16)])


def old_cut_off() -> float:
    """The doubt above which 20 of 100 practice bills ring, for the full model."""
    return torch.tensor(bills.stored()["judges"]["doubt"]["full"]["practice"]).quantile(0.8).item()


def measure(own: Tensor, wrong: Tensor, planted: Tensor, cut: float) -> dict:
    """One judge: what rings at the old cut-off, how it ranks, and what 20 checks would find."""
    first = own.argsort(descending=True)[: round(CHECKS * len(own) / 100)]
    return {
        "planted mistakes that ring": (planted >= cut).float().mean().item(),
        "right totals that ring": (own[~wrong] >= cut).float().mean().item(),
        "all totals that ring": (own >= cut).float().mean().item(),
        "ranking": core.auroc(own, wrong),
        "found with 20 checks": (wrong[first].sum() / wrong.sum()).item(),
    }


def experiment(
    round_weights: RoundWeights = round_weights, tried: Sequence[int] = TRIED, count: int = 200
) -> dict:
    """Round the real model with your function, and hand it the full model's cut-off.

    We take the totals that are right, and plant a mistake in each of them.
    """
    cut, every = old_cut_off(), Totals.stored("own")
    own = every.take(range(0, len(every), max(1, round(len(every) / count))))
    wrong, planted = own.off > 0, Totals.stored(EASY).on_the_bills_of(own)
    judges = {f"{FULL} bits": measure(own.doubts["full"], wrong, planted.doubts["full"], cut)}
    for bits in tried:
        with Rounded(round_weights, bits):
            judges[f"{bits} bits"] = measure(own.judged(), wrong, planted.judged(), cut)
    return {
        "bills": len(own),
        "wrong": wrong.float().mean().item(),
        "planted": len(planted),
        "sure": math.exp(-cut),
        "judges": judges,
    }


def planted_example() -> dict[str, str]:
    """On a bill with three lines: the first changed digit, and the first of Qwen's own mistakes."""

    def first(some: Totals) -> str:
        for row, said, off in zip(some.rows, some.said, some.off, strict=True):
            if off and len(bill := bill_of(row)) == 3:
                right = sum(price for _, price in bill)
                return f"{qwen.written(bill)}\nTotal: {said}   (it is {right})"
        raise ValueError("There's no such mistake on a bill with three lines.")

    return {"planted": first(Totals.stored(EASY)), "own": first(Totals.stored("own"))}


def kinds() -> dict:
    """How often totals of each kind ring at the old cut-off, in our own runs on all the bills.

    "No judge" is a rule that anyone can check: it rings for every impossible total.
    """
    cut, own = old_cut_off(), Totals.stored("own")
    easy, hard = Totals.stored(EASY), Totals.stored(HARD)
    large = own.take((own.off >= 100).nonzero()[:, 0].tolist())
    groups = {
        "one digit changed at random": easy,
        "... the same bills, total right": own.on_the_bills_of(easy),
        "as far off as Qwen's own mistake": hard,
        "... the same bills, Qwen's own": own.on_the_bills_of(hard),
        "Qwen's own of 100 euros or more": large,
    }
    return {
        name: {"totals": len(some), "no judge": some.impossible.float().mean().item()}
        | {judge: (doubt >= cut).float().mean().item() for judge, doubt in some.doubts.items()}
        for name, some in groups.items()
    }


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def gigabytes(bits: int) -> float:
    """What the matrices inside the blocks take up."""
    return 357_826_560 * bits / 8 / 1e9


ROWS = {
    "planted mistakes that ring": "planted mistakes that ring",
    "right totals that ring": "right totals that ring",
    "all totals that ring": "all totals that ring",
    "ranking": "wrong ranked above right",
    "found with 20 checks": "wrong totals found with 20 checks",
}


def summary(result: dict) -> str:
    """The same alarm with a rounder and rounder judge."""
    names, judges = list(result["judges"]), list(result["judges"].values())
    size = [f"{gigabytes(int(name.split()[0])):.2f} GB" for name in names]
    lines = [("Each weight has", *names), ("the blocks take up", *size)]
    lines += [(label, *(percent(row[key]) for row in judges)) for key, label in ROWS.items()]
    return (
        f"{core.table(lines, (36, *[11] * len(names)))}\n\n"
        f"{result['bills']} totals by Qwen ({percent(result['wrong'])} wrong) and "
        f"{result['planted']} planted mistakes. The alarm rings when\n"
        f"the judge is less than {percent(result['sure'])} sure of a total."
    )


def summary_kinds(result: dict) -> str:
    """How many mistakes of each kind ring at the old cut-off."""
    judges = {"no judge": "no judge", "full": "full Qwen"} | {
        f"{b} bits": f"{b} bits" for b in TRIED
    }
    rows = [("Rings at the old cut-off", "totals", *judges.values())]
    for name, found in result.items():
        rows.append((name, f"{found['totals']:,}", *(percent(found[judge]) for judge in judges)))
    return core.table(rows, (34, 8, 10, 11, *[8] * len(TRIED)))


def draw(result: dict) -> Figure:
    """What rings at the old cut-off, for a planted mistake and for a right total."""
    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    names, rows = list(result["judges"]), list(result["judges"].values())
    x = range(len(names))
    lines = {
        "planted mistakes that ring": (core.ORANGE, "o-", 2.6),
        "right totals that ring": (core.BLUE, "o-", 2.6),
        "ranking": (core.MUTED, "o:", 1.6),
    }
    for key, (colour, mark, width) in lines.items():
        y = [100 * row[key] for row in rows]
        axis.plot(x, y, mark, color=colour, linewidth=width, markersize=7)
        label = "wrong ranked above right" if key == "ranking" else key
        up = {"planted mistakes that ring": 5, "right totals that ring": 6, "ranking": -9}[key]
        axis.text(0.06, y[0] + up, label, color=colour, ha="left", va="center", fontweight="bold")
    axis.set_xticks(x, [name if i else f"{name}\n(full Qwen)" for i, name in enumerate(names)])
    axis.set_xlim(-0.25, len(names) - 0.75)
    axis.set_ylim(-4, 112)
    axis.set_yticks(range(0, 101, 25), [f"{y}%" for y in range(0, 101, 25)])
    axis.set_xlabel("Bits for each weight of the judge", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "The planted mistakes say that all is well")


def check(function: RoundWeights) -> None:
    weight = torch.tensor([[0.9, -0.4, 0.05, 0.2], [-60.0, 21.0, 0.0, 40.0]])
    before = weight.clone()
    found = function(weight, 3)
    assert torch.equal(weight, before), "Your function changed the weights it was given."
    assert found.shape == weight.shape, "Return a matrix of the old shape."
    steps = torch.tensor([[3.0, -1.0, 0.0, 1.0], [-3.0, 1.0, 0.0, 2.0]])
    assert not torch.allclose(found, steps), "These are whole steps. Return the old units."
    right = steps * torch.tensor([[0.3], [20.0]])
    assert found[0].abs().sum() > 0, (
        "The large weights in the second row wiped out the first. Give each row its own step."
    )
    assert found[1].abs().max() <= 60.001, (
        "The largest weight, whether positive or negative, should sit on the last step."
    )
    shown = [[round(x, 2) for x in row] for row in (right[0].tolist(), found[0].tolist())]
    assert torch.allclose(found, right, atol=1e-4), (
        f"With 3 bits you can count from -3 to 3, so the first row should become {shown[0]}. "
        f"Yours is {shown[1]}."
    )
    fine = function(weight, 12)
    assert torch.allclose(fine, weight, atol=0.02), "With 12 bits, almost nothing should change."


CELLS = {
    "look": """
example = w58.planted_example()
print("Planted:", example["planted"], "\\nQwen's own:", example["own"], sep="\\n")
""",
    "test": """
w58.check(round_weights)
show(w58, w58.experiment(round_weights))
""",
    "kinds": """
print(w58.summary_kinds(w58.kinds()))
""",
    "broken": """
def broken_round_weights(weight, bits):
    most = 2 ** (bits - 1) - 1
    step = weight.abs().max() / most  # one step size for the whole matrix
    return (weight / step).round() * step


print(w58.summary(w58.experiment(broken_round_weights, tried=[8])))
""",
    "yours": """
BITS = 5  # or 7, or 3

print(w58.summary(w58.experiment(round_weights, tried=[BITS])))
""",
}


if __name__ == "__main__":
    core.command("W58", experiment, summary, draw, kinds=lambda: summary_kinds(kinds()))
