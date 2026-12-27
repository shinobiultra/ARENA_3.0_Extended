"""The bills, the ways to write them down, and what Qwen answered.

`collect.py` asks the models once and keeps the answers in `results/answers.json`. The five weeks
read that file, so their analysis takes seconds and needs no model.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from itertools import permutations
from pathlib import Path

import torch
from torch import Tensor

from .qwen import Bill, Style, written

ANSWERS = Path(__file__).parent / "results" / "answers.json"
TOP = 99  # prices run from 2 to 99 whole euros
# In English, and in German with the article that "Ich kaufe" asks for.
THINGS = {
    "lamp": "eine Lampe",
    "chair": "einen Stuhl",
    "table": "einen Tisch",
    "mirror": "einen Spiegel",
    "clock": "eine Uhr",
    "vase": "eine Vase",
    "rug": "einen Teppich",
    "kettle": "einen Kessel",
    "pan": "eine Pfanne",
    "bowl": "eine Schüssel",
    "basket": "einen Korb",
    "pillow": "ein Kissen",
    "blanket": "eine Decke",
    "curtain": "einen Vorhang",
    "shelf": "ein Regal",
    "desk": "einen Schreibtisch",
    "stool": "einen Hocker",
    "candle": "eine Kerze",
    "frame": "einen Rahmen",
    "plant": "eine Pflanze",
    "towel": "ein Handtuch",
    "fan": "einen Ventilator",
    "bucket": "einen Eimer",
    "heater": "eine Heizung",
    "toaster": "einen Toaster",
    "blender": "einen Mixer",
    "teapot": "eine Teekanne",
    "tray": "ein Tablett",
    "ladder": "eine Leiter",
    # Only on the bill that every conversation starts with.
    "spoon": "einen Löffel",
    "glass": "ein Glas",
    "mat": "eine Matte",
}
SOLD = tuple(THINGS)[:-3]


def draw(count: int, lines: int, seed: int) -> list[Bill]:
    """`count` bills with that many lines, all with different things on them."""
    rng = random.Random(f"{seed}, {lines} lines")
    return [[(t, rng.randint(2, TOP)) for t in rng.sample(SOLD, lines)] for _ in range(count)]


def orders(bill: Bill, most: int = 6) -> list[tuple[int, ...]]:
    """Up to six different orders for the lines of a bill."""
    every = list(permutations(range(len(bill))))
    return random.Random(str(bill)).sample(every, min(most, len(every)))


def voucher(bill: Bill) -> int:
    """How much the customer's voucher takes off. At least one euro is left to pay."""
    return min(random.Random(str(bill)).choice((5, 10, 15, 20)), sum(p for _, p in bill) - 1)


def style(sentence: bool = False, german: bool = False, coupon: bool = False) -> Style:
    """A way to write a bill down. The three changes can be combined."""

    def write(bill: Bill) -> tuple[str, str, int]:
        less = voucher(bill) if coupon else 0
        joint, a, begin = " and ", "a {} for {}", "Total: "
        question, buy = "Add up this bill.", "I buy {}."
        only, minus = "Answer with the total only, as a number.", "voucher: -{}"
        if sentence:
            question, minus = "How much is this altogether?", " I have a voucher for {}."
        if german:
            joint, a, begin = " und ", "{} für {}", "Summe: "
            question, buy = "Rechne diese Rechnung zusammen.", "Ich kaufe {}."
            only, minus = "Antworte nur mit der Summe, als Zahl.", "Gutschein: -{}"
        if german and sentence:
            question, minus = "Wie viel macht das zusammen?", " Ich habe einen Gutschein über {}."
        names = [THINGS[thing] if german else thing for thing, _ in bill]
        prices = [price for _, price in bill]
        if sentence:
            bought = [a.format(*pair) for pair in zip(names, prices, strict=True)]
            text = buy.format(f"{', '.join(bought[:-1])}{joint}{bought[-1]}")
        else:
            text = "\n".join(
                f"{name.split()[-1]}: {price}" for name, price in zip(names, prices, strict=True)
            )
            minus = f"\n{minus}"
        text += minus.format(less) if coupon else ""
        return f"{question} {only}\n\n{text}", begin, sum(prices) - less

    return write


# Other ways to write the same bills down, for W59.
MOVES = {
    "home": {},
    "a voucher": {"coupon": True},
    "a sentence": {"sentence": True},
    "German": {"german": True},
}
# Another bill to show Qwen as the worked one, for W60.
OTHER_WORKED = "another worked bill"
WORKED = [("fork", 8), ("plate", 61), ("cup", 30), ("jug", 9)]


@dataclass(frozen=True)
class Answers:
    """Totals that a model wrote. All fields have one entry per total."""

    bill: Tensor  # the same number means the same lines, in another order
    lines: Tensor  # how many lines the bill has
    asked: tuple[Bill, ...]  # the lines in the order that the model saw
    said: Tensor  # the total it wrote
    right: Tensor  # the total a calculator gives
    logs: tuple[tuple[float, ...], ...]  # log-probability of each digit, then of stopping

    def __len__(self) -> int:
        return len(self.said)

    def take(self, rows: Tensor) -> Answers:
        """Only some of the totals, given as a mask or as row numbers."""
        rows = rows.nonzero()[:, 0] if rows.dtype == torch.bool else rows
        picks = rows.tolist()
        return Answers(
            self.bill[rows],
            self.lines[rows],
            tuple(self.asked[i] for i in picks),
            self.said[rows],
            self.right[rows],
            tuple(self.logs[i] for i in picks),
        )

    @cached_property
    def doubt(self) -> Tensor:
        """Minus the log-probability of the whole total. More means less sure."""
        return -torch.tensor([sum(logs) for logs in self.logs])

    @cached_property
    def first(self) -> Tensor:
        """The doubt about the first digit alone."""
        return -torch.tensor([logs[0] for logs in self.logs])

    @cached_property
    def last(self) -> Tensor:
        """The doubt about the last digit alone."""
        return -torch.tensor([logs[-2] for logs in self.logs])

    @cached_property
    def off(self) -> Tensor:
        """By how many euros the total is wrong."""
        return (self.said - self.right).abs().float()

    @cached_property
    def wrong(self) -> Tensor:
        return self.said != self.right

    def show(self, row: int) -> str:
        sure = 100 * torch.exp(-self.doubt[row]).item()
        verdict = f"wrong, it is {self.right[row]}" if self.wrong[row] else "right"
        return (
            f"{written(self.asked[row])}\nTotal: {self.said[row]}   ({sure:.0f}% sure, {verdict})"
        )


@lru_cache(maxsize=1)
def stored() -> dict:
    """Everything that `collect.py` kept."""
    return json.loads(ANSWERS.read_text(encoding="utf-8"))


def answers(part: dict, rows: Sequence[list], how: Style | None = None) -> Answers:
    """Turn stored rows into `Answers`. The few replies that aren't a number are left out."""
    from .qwen import plain

    rows = [row for row in rows if row[2].isdigit()]
    asked = tuple([tuple(part["bills"][row[0]][int(j)]) for j in row[1]] for row in rows)
    return Answers(
        torch.tensor([row[0] for row in rows]),
        torch.tensor([len(bill) for bill in asked]),
        asked,
        torch.tensor([int(row[2]) for row in rows]),
        torch.tensor([(how or plain)(bill)[2] for bill in asked]),
        tuple(tuple(row[3]) for row in rows),
    )


def home() -> Answers:
    """1,800 bills with two, three or four lines, each in up to six orders."""
    part = stored()["home"]
    return answers(part, part["rows"])


def practice() -> Answers:
    """1,500 other bills, for everything that has to be chosen before the results."""
    part = stored()["practice"]
    return answers(part, part["rows"])


def fresh() -> Answers:
    """400 new bills with three lines, asked after we had written down what is left of the claim."""
    part = stored()["fresh"]
    return answers(part, part["rows"])


def renamed() -> Answers:
    """The same prices in the same order, with other things on the bill. Six bills are one here."""
    part = stored()["renamed"]
    found = answers(part, part["rows"])
    return replace(found, bill=found.bill // 6)


def moved(name: str) -> Answers:
    """The first 200 bills of each length, asked in another way: see `MOVES` and `OTHER_WORKED`."""
    kept = stored()
    return answers(kept["home"], kept["moves"][name], style(**MOVES.get(name, {})))


def larger() -> Answers:
    """Qwen3-1.7B on 1,200 of the bills at home."""
    part = stored()["larger"]
    return answers(part, part["rows"])
