"""W58: a judge with rounder weights. Which test tells you that it broke?

W57's alarm needs Qwen's doubt, and so it needs all of Qwen in memory. We store every weight with
fewer bits, let the rounded Qwen judge the same totals, and keep the old cut-off.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import bills, core, qwen

ALARMS = 20  # of every 100 practice bills, with the full model
TRIED = (8, 6, 4)
FULL = 32
RANDOM = "a random digit"
KINDS = {RANDOM: "one digit changed at random", "off by ten": "ten too many or too few"}
KINDS |= {"borrowed": "borrowed from another order", "own": "Qwen's own mistakes"}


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


def bill_of(part: str, row: int) -> qwen.Bill:
    """The lines behind a stored answer, in the order that Qwen saw."""
    kept = bills.stored()[part]
    number, order = kept["rows"][row][:2]
    return [tuple(kept["bills"][number][int(j)]) for j in order]


def some(key: str, count: int) -> list[int]:
    """About `count` of the stored totals of one kind, spread evenly."""
    pairs = bills.stored()["judges"]["work"][key]
    chosen = range(0, len(pairs), max(1, len(pairs) // count))
    return [i for i in chosen if pairs[i][1].isdigit()]


def judged(key: str, picks: Sequence[int]) -> Tensor:
    """How much the model in memory, rounded or not, doubts these totals."""
    pairs = bills.stored()["judges"]["work"][key]
    part = "practice" if key == "practice" else "home"
    texts = [qwen.prompt(bill_of(part, pairs[i][0])) for i in picks]
    return torch.tensor([-sum(x) for x in qwen.judge(texts, [pairs[i][1] for i in picks], batch=16)])


def is_wrong(key: str, picks: Sequence[int]) -> Tensor:
    pairs = bills.stored()["judges"]["work"][key]
    right = [sum(price for _, price in bill_of("home", pairs[i][0])) for i in picks]
    return torch.tensor([int(pairs[i][1]) != r for i, r in zip(picks, right, strict=True)])


def measure(doubt: dict[str, Tensor], wrong: Tensor, old: float) -> dict:
    """One judge: what rings at the old cut-off, how it ranks, and what a new cut-off would do."""

    def at(cut: float) -> dict:
        rings = doubt["own"] >= cut
        return {
            "rings": rings.float().mean().item(),
            "right totals that ring": rings[~wrong].float().mean().item(),
            "own mistakes that ring": rings[wrong].float().mean().item(),
        }

    return {
        "planted mistakes that ring": (doubt[RANDOM] >= old).float().mean().item(),
        "ranking": core.auroc(doubt["own"], wrong),
        **at(old),
        "new cut-off": at(top_share(doubt["practice"])),
    }


def top_share(doubt: Tensor) -> float:
    """The cut-off that lets 20 of 100 practice bills ring. It needs no right answers."""
    return doubt.quantile(1 - ALARMS / 100).item()


def experiment(
    round_weights: RoundWeights = round_weights, tried: Sequence[int] = TRIED, count: int = 300
) -> dict:
    """Round the real model with your function, and hand it the full model's cut-off."""
    work, stored = (bills.stored()["judges"][key] for key in ("work", "doubt"))
    old = top_share(torch.tensor(stored["full"]["practice"]))
    picks = {"own": some("own", count), RANDOM: some(RANDOM, count // 2)}
    picks["practice"] = some("practice", count // 2)
    wrong = is_wrong("own", picks["own"])
    full = {key: torch.tensor(stored["full"][key])[rows] for key, rows in picks.items()}
    judges = {f"{FULL} bits": measure(full, wrong, old)}
    for bits in tried:
        with Rounded(round_weights, bits):
            doubt = {key: judged(key, rows) for key, rows in picks.items()}
        judges[f"{bits} bits"] = measure(doubt, wrong, old)
    return {
        "bills": len(wrong),
        "wrong": wrong.float().mean().item(),
        "planted": len(picks[RANDOM]),
        "sure": torch.exp(torch.tensor(-old)).item(),
        "judges": judges,
        "example": planted_example(work),
    }


def planted_example(work: dict) -> dict[str, str]:
    """The first planted mistake on a bill with three lines, and the first of Qwen's own."""

    def first(key: str) -> str:
        for row, total in work[key]:
            bill = bill_of("home", row)
            right = sum(price for _, price in bill)
            if len(bill) == 3 and total.isdigit() and int(total) != right:
                return f"{qwen.written(bill)}\nTotal: {total}   (it is {right})"
        raise ValueError(f"No mistake of the kind {key!r} on a bill with three lines.")

    return {"planted": first(RANDOM), "own": first("own")}


def kinds() -> dict:
    """Four kinds of mistakes, from the easiest to find to Qwen's own, on all the stored bills."""
    judges = bills.stored()["judges"]
    own = list(range(len(judges["work"]["own"])))
    own = [i for i in own if judges["work"]["own"][i][1].isdigit()]
    wrong = is_wrong("own", own)
    old = top_share(torch.tensor(judges["doubt"]["full"]["practice"]))
    found = {}
    for name, doubts in judges["doubt"].items():
        written = torch.tensor(doubts["own"])[own] >= old
        found[name] = {
            **{key: (torch.tensor(doubts[key]) >= old).float().mean().item() for key in KINDS},
            "own": written[wrong].float().mean().item(),
            "right": written[~wrong].float().mean().item(),
            "rings": written.float().mean().item(),
            "ranking": core.auroc(torch.tensor(doubts["own"])[own], wrong),
        }
    counts = {key: len(judges["work"][key]) for key in KINDS}
    return {"counts": counts | {"own": int(wrong.sum()), "right": int((~wrong).sum())}, "judges": found}


def gigabytes(bits: int) -> float:
    """What the matrices inside the blocks take up."""
    return 357_826_560 * bits / 8 / 1e9


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def summary(result: dict) -> str:
    """The same alarm with a rounder and rounder judge."""
    names = list(result["judges"])
    lines = [("Each weight has", *names), ("the blocks take up", *(
        f"{gigabytes(int(name.split()[0])):.2f} GB" for name in names
    ))]
    for key in ("planted mistakes that ring", "right totals that ring", "rings"):
        label = "all totals that ring" if key == "rings" else key
        lines.append((label, *(percent(row[key]) for row in result["judges"].values())))
    lines.append(("ranking (50 is a coin flip)", *(f"{100 * r['ranking']:.0f}" for r in result["judges"].values())))
    lines.append(("with a new cut-off: all that ring", *(
        percent(row["new cut-off"]["rings"]) for row in result["judges"].values()
    )))
    lines.append(("... Qwen's mistakes that ring", *(
        percent(row["new cut-off"]["own mistakes that ring"]) for row in result["judges"].values()
    )))
    return (
        f"{core.table(lines, (36, *[11] * len(names)))}\n\n"
        f"{result['bills']} totals by Qwen ({percent(result['wrong'])} wrong) and "
        f"{result['planted']} planted mistakes. The old cut-off rings when the judge\n"
        f"gives a total less than {percent(result['sure'])}."
    )


def summary_kinds(result: dict) -> str:
    """How many mistakes of each kind ring at the old cut-off."""
    shown = [name for name in ("full", "8 bits", "6 bits", "4 bits") if name in result["judges"]]
    rows = [("Rings at the old cut-off", "totals", *shown)]
    for key, label in {**KINDS, "right": "right totals"}.items():
        cells = (percent(result["judges"][name][key]) for name in shown)
        rows.append((label, f"{result['counts'][key]:,}", *cells))
    return core.table(rows, (32, 8, *[9] * len(shown)))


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
example = w58.planted_example(bills.stored()["judges"]["work"])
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


show(w58, w58.experiment(broken_round_weights, tried=[8]))
""",
    "yours": """
BITS = 5  # or 7, or 3

show(w58, w58.experiment(round_weights, tried=[BITS]))
""",
}


if __name__ == "__main__":
    core.command("W58", experiment, summary, draw, kinds=lambda _: summary_kinds(kinds()))
