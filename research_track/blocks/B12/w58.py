"""W58: a judge with rounder weights. Which test tells you that it broke?

W57's alarm needs Qwen's doubt, and so it needs all of Qwen in memory. We simulate storing the
matrices in fewer bits, let the rounded Qwen judge the same totals, and keep the old cut-off.
"""

from __future__ import annotations

import math
import time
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
FULL = "32 bits"
DRAWS = 1000
SAMPLE = 16  # bills for your own judges
EASY, HARD = "a random digit", "as far off"  # two ways to plant a mistake
TRUTH = "the truth"  # the right total, under a bill that Qwen got wrong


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
        self.saved: list[tuple[Tensor, Tensor]] = []

    @torch.no_grad()
    def __enter__(self) -> None:
        _, model = qwen.load()
        try:
            for name, layer in model.named_modules():
                if isinstance(layer, torch.nn.Linear) and name != "lm_head":
                    weight = layer.weight
                    # Keep the compact checkpoint precision only where it loses nothing.
                    full = weight.to("cpu", copy=True)
                    small = full.bfloat16()
                    self.saved.append((weight, small if torch.equal(full, small) else full))
                    weight.copy_(self.round_weights(weight, self.bits))
        except BaseException:
            # Python skips __exit__ if rounding fails or you interrupt this cell on entry.
            self.__exit__()
            raise

    @torch.no_grad()
    def __exit__(self, *_error) -> None:
        try:
            self._restore()
        except BaseException:
            # If the interrupt came during a copy, finish putting the weights back first.
            self._restore()
            raise

    def _restore(self) -> None:
        while self.saved:
            weight, original = self.saved[-1]
            weight.copy_(original)
            self.saved.pop()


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
    doubts: dict[str, Tensor]  # how much each judge doubted them in our full run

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
    return torch.tensor(bills.stored()["judges"]["doubt"][FULL]["practice"]).quantile(0.8).item()


def let_them_judge(
    round_weights: RoundWeights, tried: Sequence[int] = TRIED, count: int = SAMPLE
) -> dict[str, dict]:
    """Round the real model with your function, and let every rounded judge read a small sample.

    These are `count` bills that Qwen got right, each with the right total and with a planted
    mistake. How many of them ring at the old cut-off?
    """
    cut, easy = old_cut_off(), Totals.stored(EASY)
    planted = easy.take(range(0, len(easy), len(easy) // count)[:count])
    right, found = Totals.stored("own").on_the_bills_of(planted), {}
    for bits in tried:
        began = time.time()
        with Rounded(round_weights, bits):
            found[f"{bits} bits"] = {
                "planted mistakes that ring": share(planted.judged() >= cut),
                "Qwen's right totals that ring": share(right.judged() >= cut),
            }
        print(f"{bits} bits: {time.time() - began:.0f} seconds")
    return found


def share(rings: Tensor) -> list[float]:
    """How many ring, with a 95% interval over the bills."""
    return [rings.float().mean().item(), *core.interval(rings.float())]


CutOff = Callable[[Tensor], Tensor]


def measure(own: Tensor, wrong: Tensor, planted: Tensor, cut: float, full: Tensor) -> dict:
    """One judge: what rings at its cut-off, how it ranks, and what 20 checks would find.

    `full` is the doubt of the full Qwen, for the same totals. Each number comes with a 95%
    interval over the bills.
    """
    generator = torch.Generator().manual_seed(0)
    draws: dict[str, list[float]] = {"ranking": [], "found with 20 checks": [], "ranking lost": []}
    for draw in range(DRAWS + 1):
        pick = torch.randint(len(own), (len(own),), generator=generator) if draw else slice(None)
        doubt, bad = own[pick], wrong[pick]
        first = doubt.argsort(descending=True)[: round(CHECKS * len(own) / 100)]
        draws["ranking"].append(core.auroc(doubt, bad))
        draws["ranking lost"].append(core.auroc(full[pick], bad) - draws["ranking"][-1])
        draws["found with 20 checks"].append((bad[first].sum() / bad.sum()).item())
    ends = torch.tensor([0.025, 0.975])
    return {
        "planted mistakes that ring": share(planted >= cut),
        "Qwen's right totals that ring": share(own[~wrong] >= cut),
        "all totals that ring": share(own >= cut),
        **{k: [v[0], *torch.tensor(v[1:]).quantile(ends).tolist()] for k, v in draws.items()},
    }


def experiment(yours: dict[str, dict] | None = None, cut_off: CutOff | None = None) -> dict:
    """Give every judge the full model's cut-off, and see which test notices what goes wrong.

    The judges come from our full run. `yours` is what `let_them_judge` found for your own sample.
    With `cut_off`, every judge gets a cut-off of its own.
    """
    own, planted = Totals.stored("own"), Totals.stored(EASY)
    wrong = own.off > 0
    cuts = {
        name: float(cut_off(doubt)) if cut_off else old_cut_off()
        for name, doubt in own.doubts.items()
    }
    judges = {
        name: measure(doubt, wrong, planted.doubts[name], cuts[name], own.doubts[FULL])
        for name, doubt in own.doubts.items()
    }
    return {
        "bills": len(own),
        "wrong": int(wrong.sum()),
        "planted": len(planted),
        "rings below": {name: math.exp(-cut) for name, cut in cuts.items()},
        "judges": judges,
        "yours": yours,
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
    """How often totals of each kind ring at the old cut-off, in our full run.

    "A rule" is one that anyone can check without a model: it rings for every impossible total.
    """
    cut, own = old_cut_off(), Totals.stored("own")
    easy, hard = Totals.stored(EASY), Totals.stored(HARD)
    groups = {
        "On bills that Qwen got right": {
            "one digit changed at random": easy,
            "its own total, which is right": own.on_the_bills_of(easy),
        },
        "On bills that Qwen got wrong": {
            "as far off, on the other side": hard,
            "its own total, which is wrong": own.on_the_bills_of(hard),
            "the right total": Totals.stored(TRUTH),
        },
    }
    return {
        group: {
            name: {"totals": len(some), "a rule": share(some.impossible)}
            | {judge: share(doubt >= cut) for judge, doubt in some.doubts.items()}
            for name, some in rows.items()
        }
        for group, rows in groups.items()
    }


def plant(my_mistake: Callable[[list[int], int], int], count: int = 40) -> str:
    """Write your own wrong total under bills that Qwen got wrong. How often does it ring?"""
    cut, hard, said, right = old_cut_off(), Totals.stored(HARD), [], []
    hard = hard.take(range(0, len(hard), len(hard) // count)[:count])
    own, truth = (Totals.stored(kind).on_the_bills_of(hard) for kind in ("own", TRUTH))
    for row in hard.rows:
        prices = [price for _, price in bill_of(row)]
        said.append(str(int(my_mistake(prices, sum(prices)))))
        right.append(str(sum(prices)))
        assert said[-1] != right[-1], f"For {prices} you wrote {said[-1]}, and that's right."
        assert said[-1].isdigit(), f"For {prices} you wrote {said[-1]}. Totals are above 0."
    mine = Totals(hard.rows, tuple(said), {}).judged()
    doubts = {
        "your mistake": mine,
        "as far off, on the other side": hard.doubts[FULL],
        "Qwen's own mistake": own.doubts[FULL],
        "the right total": truth.doubts[FULL],
    }
    rows = [(f"Under {len(hard)} bills that Qwen got wrong", "rings")]
    rows += [
        (name, percent((doubt >= cut).float().mean().item())) for name, doubt in doubts.items()
    ]
    quiet = [i for i, doubt in enumerate(mine.tolist()) if doubt < cut]
    same = sum(said[i] == own.said[i] for i in quiet)
    best = mine.argmin().item()
    lines = " + ".join(str(price) for _, price in bill_of(hard.rows[best]))
    return (
        f"{core.table(rows, (40, 8))}\n\n{len(quiet)} of your totals stay quiet. {same} of these "
        f"are exactly what Qwen had written.\nThe one that it believes most: {lines} = "
        f"{said[best]} ({percent(math.exp(-mine[best].item()))} sure). It's {right[best]}."
    )


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def gigabytes(bits: int) -> float:
    """What the matrices inside the blocks take up."""
    return 357_826_560 * bits / 8 / 1e9


ROWS = {
    "planted mistakes that ring": "planted mistakes that ring",
    "Qwen's right totals that ring": "Qwen's right totals that ring",
    "all totals that ring": "all totals that ring",
    "ranking": "wrong ranked above right",
    "found with 20 checks": "wrong totals found with 20 checks",
}


def spread(row: Sequence[float]) -> str:
    mean, low, high = (f"{100 * value:.0f}" for value in row)
    return f"{mean}% [{low}, {high}]"


def points(row: Sequence[float]) -> str:
    mean, low, high = (f"{100 * value:.1f}" for value in row)
    return f"{mean} points [{low}, {high}]"


def summary(result: dict) -> str:
    """The same alarm with a rounder and rounder judge. In brackets: 95% intervals over bills."""
    names, judges = list(result["judges"]), list(result["judges"].values())
    size = [f"{gigabytes(int(name.split()[0])):.2f} GB" for name in names]
    below = [f"{100 * result['rings below'][name]:.2g}% sure" for name in names]
    lines = [("Each weight has", *names), ("packed matrix entries", *size)]
    lines += [("the alarm rings below", *below)]
    lines += [(label, *(spread(row[key]) for row in judges)) for key, label in ROWS.items()]
    text = (
        f"{core.table(lines, (34, *[17] * len(names)))}\n\n"
        f"Our full run: {result['bills']:,} totals by Qwen, {result['wrong']} of them wrong, and "
        f"{result['planted']} planted mistakes.\nOn the same bills, the ranking loses\n"
        + ", ".join(
            f"{points(judges[i]['ranking lost'])} at {names[i]}" for i in range(1, len(names))
        )
        + "."
    )
    if yours := result["yours"]:
        rows = [("Your own judges, on a small sample", *yours)]
        for key in next(iter(yours.values())):
            rows.append((key, *(spread(found[key]) for found in yours.values())))
        text = f"{core.table(rows, (34, *[17] * len(yours)))}\n\n{text}"
    return text


def summary_kinds(result: dict) -> str:
    """How many totals of each kind ring at the old cut-off."""
    found = [row for rows in result.values() for row in rows.values()]
    judges = [name for name in found[0] if name.endswith("bits")]
    lines = [("What rings?", "totals", "a rule: above 99 a line", *judges)]
    for group, rows in result.items():
        lines.append((group, *[""] * (len(judges) + 2)))
        for name, row in rows.items():
            cells = (percent(row[key][0]) for key in ("a rule", *judges))
            lines.append((f"  {name}", str(row["totals"]), *cells))
    widest = max(max(m - low, high - m) for row in found for m, low, high in map(row.get, judges))
    return (
        f"{core.table(lines, (34, 8, 25, *[9] * len(judges)))}\n\n"
        f"The 95% intervals reach at most {100 * widest:.0f} points up or down."
    )


def draw(result: dict) -> Figure:
    """What rings at the old cut-off, for a planted mistake and for a right total."""
    figure, axis = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    names, rows = list(result["judges"]), list(result["judges"].values())
    x = range(len(names))
    lines = {
        "planted mistakes that ring": (core.ORANGE, "-", 2.6, 5),
        "Qwen's right totals that ring": (core.BLUE, "-", 2.6, 6),
        "ranking": (core.MUTED, ":", 1.6, -9),
    }
    for key, (colour, dash, width, up) in lines.items():
        y, low, high = ([100 * row[key][i] for row in rows] for i in range(3))
        axis.plot(x, y, dash, color=colour, linewidth=width)
        axis.fill_between(x, low, high, color=colour, alpha=0.15, linewidth=0)
        label = "wrong ranked above right" if key == "ranking" else key
        axis.text(0.06, y[0] + up, label, color=colour, ha="left", va="center", fontweight="bold")
    for name, found in (result["yours"] or {}).items():
        for key, row in found.items():
            value, low, high = (100 * part for part in row)
            at, colour = names.index(name) if name in names else None, lines[key][0]
            if at is not None:
                axis.vlines(at, low, high, color=colour, linewidth=1.2)
                axis.plot(at, value, "o", color="white", mec=colour, mew=2, markersize=8, zorder=4)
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
    found = function(weight, 3).to(weight)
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
    worst = ((found - right) / right.abs().amax(1, keepdim=True)).abs().amax(1).argmax().item()
    given, ours, yours = (
        [round(x, 2) for x in part[worst].tolist()] for part in (weight, right, found)
    )
    assert torch.allclose(found, right, atol=1e-4), (
        f"With 3 bits you can count from -3 to 3, so {given} should become {ours}. "
        f"Yours is {yours}."
    )
    for bits in (4, 8):
        most = 2 ** (bits - 1) - 1
        found, right = function(weight, bits).to(weight), round_weights(weight, bits)
        assert torch.allclose(found, right, atol=1e-4), (
            f"With {bits} bits you can count from -{most} to {most}. The first row should become "
            f"{[round(x, 4) for x in right[0].tolist()]}. Yours is "
            f"{[round(x, 4) for x in found[0].tolist()]}."
        )
    print("Your round_weights works.\n")


CELLS = {
    "look": """
example = w58.planted_example()
print("Planted:", example["planted"], "\\nQwen's own:", example["own"], sep="\\n")
""",
    "test": """
w58.check(round_weights)

yours = w58.let_them_judge(round_weights, (8, 6, 4))  # runs the model
show(w58, w58.experiment(yours))
""",
    "kinds": """
print(w58.summary_kinds(w58.kinds()))
""",
    "broken": """
def its_own_cut_off(doubts):
    # Whatever the judge says about these bills, the alarm rings for the top 20 of 100.
    return doubts.quantile(0.8)


print(w58.summary(w58.experiment(cut_off=its_own_cut_off)))
""",
    "yours": """
def my_mistake(prices, right):
    # A wrong total that Qwen might believe. Here somebody forgot to carry a ten.
    return right - 10


print(w58.plant(my_mistake))
""",
}


if __name__ == "__main__":
    core.command(
        "W58",
        experiment,
        summary,
        draw,
        kinds=lambda: summary_kinds(kinds()),
        live=lambda: summary(experiment(let_them_judge(round_weights))),
    )
