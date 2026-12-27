"""Ask the models about every bill in this block, and keep the answers.

    python -m research_track.blocks.B12.collect                    # Qwen2.5 and SmolLM2
    python -m research_track.blocks.B12.collect --larger --save    # then Qwen3
    python -m research_track.blocks.B12.collect --share 0.01       # a taste of it, on a CPU too

On a GPU, the first takes about 12 minutes and 3 GB. The second needs 5 GB and should take about 3
minutes. Each finished part is kept in a cache folder, so a run that stops picks up where it was.
`--save` puts all parts together and replaces `results/answers.json`, which all five weeks read.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path

import torch

from . import bills, inside, qwen

CACHE = Path(os.environ.get("B12_CACHE", Path.home() / ".cache" / "arena-b12"))
BLOCK = 18  # of 24: where the probe reads. We picked it on other bills.


def limit_memory() -> None:
    """On a shared GPU, never use more than we reserved. CUDA itself needs about 500 MiB."""
    if reserved := os.environ.get("GPU_NEED_MIB"):
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction((int(reserved) - 500) / total)


def ask(
    asked: list,
    style: qwen.Style = qwen.plain,
    name: str = qwen.MODEL,
    read=(),
    worked: qwen.Bill = qwen.EXAMPLE,
) -> dict:
    """What a model writes for each (bill number, order, bill), and how sure it was."""
    texts = [qwen.prompt(bill, style, name, worked=worked) for *_, bill in asked]
    out = qwen.reply(texts, name, batch=32, read=read)
    said, states = out if read else (out, None)
    rows = [
        [number, "".join(map(str, order)), text, [round(x, 4) for x in logs]]
        for (number, order, _), (text, logs) in zip(asked, said, strict=True)
    ]
    return {"rows": rows, "states": states}


def in_order(some: list[qwen.Bill]) -> list:
    return [(i, range(len(bill)), bill) for i, bill in enumerate(some)]


def practice(share: float) -> dict:
    """Bills for fitting the probe and for setting cut-offs, in one order each."""
    some = [bill for lines in (2, 3, 4) for bill in bills.draw(round(500 * share), lines, 56)]
    return {"bills": some, **ask(in_order(some), read=(BLOCK,))}


def in_many_orders(some: list[qwen.Bill]) -> list:
    return [
        (i, order, [bill[j] for j in order])
        for i, bill in enumerate(some)
        for order in bills.orders(bill)
    ]


def home(share: float, name: str = qwen.MODEL, two: int = 1000) -> dict:
    """The bills that the results are about, in up to six orders each."""
    counts = {2: two, 3: 400, 4: 400}
    some = [bill for n, count in counts.items() for bill in bills.draw(round(count * share), n, 57)]
    read = (BLOCK,) if name == qwen.MODEL else ()
    return {"bills": some, **ask(in_many_orders(some), name=name, read=read)}


def fresh(fitted: dict, tested: dict, share: float) -> dict:
    """400 new bills with three lines, to confirm what is left of the claim in W60.

    We wrote the claim down before we asked these. None of them has the prices of an earlier bill.
    """

    def prices(bill: qwen.Bill) -> list[int]:
        return sorted(price for _, price in bill)

    seen = [prices(bill) for part in (fitted, tested) for bill in part["bills"]]
    new = [bill for bill in bills.draw(500, 3, 60) if prices(bill) not in seen]
    some = new[: round(400 * share)]
    return {"bills": some, **ask(in_many_orders(some))}


def renamed(tested: dict, share: float) -> dict:
    """The same prices in the same order, six times, with other things on the bill each time.

    These are the bills with three lines at home, in one order each. Bills 0 to 5 have the prices
    of the first one, and so on.
    """
    rng, some = random.Random(59), []
    for bill in [bill for bill in tested["bills"] if len(bill) == 3][: round(400 * share)]:
        prices = [price for _, price in bill]
        some += [list(zip(rng.sample(bills.SOLD, 3), prices, strict=True)) for _ in range(6)]
    return {"bills": some, **ask(in_order(some))}


def moves(tested: dict, share: float) -> dict[str, list]:
    """The same bills in the same orders, asked in other ways. 200 bills of each length."""
    lengths = [len(bill) for bill in tested["bills"]]
    kept = {i for n in (2, 3, 4) for i in rows_with(lengths, n)[: round(200 * share)]}
    asked = [(row[0], row[1], bill_of(tested, row)) for row in tested["rows"] if row[0] in kept]
    changed = {name: how for name, how in bills.MOVES.items() if how}
    found = {name: ask(asked, bills.style(**how))["rows"] for name, how in changed.items()}
    return found | {bills.OTHER_WORKED: ask(asked, worked=bills.WORKED)["rows"]}


def rows_with(values: list, wanted) -> list[int]:
    return [i for i, value in enumerate(values) if value == wanted]


def bill_of(part: dict, row: list) -> qwen.Bill:
    return [part["bills"][row[0]][int(j)] for j in row[1]]


def asked_directly(part: dict) -> list[float]:
    """Show Qwen its own total and ask whether it's right. More means a stronger No."""
    texts = [qwen.prompt(bill_of(part, row), said=row[2]) for row in part["rows"]]
    return [round(x, 3) for x in qwen.says_no(texts, batch=32)]


def probe(fitted: dict, tested: dict) -> list[float]:
    """Fit a linear probe on the practice bills. How strongly does it say "wrong" for the others?

    It reads Qwen's state just before the first digit of the total.
    """
    known, new = (part["states"][:, 0, 0].double() for part in (fitted, tested))
    rows = fitted["rows"]
    right = [str(sum(price for _, price in fitted["bills"][row[0]])) for row in rows]
    wrong = torch.tensor([row[2] != total for row, total in zip(rows, right, strict=True)]).double()
    middle, spread = known.mean(0), known.std(0) + 1e-3
    known, new = (known - middle) / spread, (new - middle) / spread
    # Ridge regression in its dual form: there are about as many bills as numbers in a state.
    gram = known @ known.T + 0.5 * known.shape[1] * torch.eye(len(known), dtype=torch.double)
    weights = known.T @ torch.linalg.solve(gram, wrong - wrong.mean())
    return [round(x, 4) for x in (new @ weights).tolist()]


def one_wrong_digit(total: str, rng: random.Random) -> str:
    """The same total with one digit changed. It keeps its length."""
    place = rng.randrange(len(total))
    old = total[place]
    new = rng.choice([d for d in "0123456789" if d != old and (d != "0" or place > 0)])
    return total[:place] + new + total[place + 1 :]


def as_far_off(total: str, right: int) -> str | None:
    """Another wrong total, just as far off, on the other side of the right one.

    None if it doesn't have as many digits, because then the two doubts add up different numbers of
    steps.
    """
    other = 2 * right - int(total)
    return str(other) if other > 0 and len(str(other)) == len(total) else None


def for_judges(fitted: dict, tested: dict) -> dict[str, list]:
    """What the cheaper judges have to score, as (row number, total) pairs.

    `own` holds one order of each bill, with the total that Qwen wrote. If that total is right, we
    plant a mistake in it by changing one digit at random. If it is wrong, we plant another wrong
    total for the same bill, just as far off, and also write the right one. `practice` is there for
    setting a cut-off.
    """
    rows, rng = tested["rows"], random.Random(58)
    orders: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        orders.setdefault(row[0], []).append(i)
    lengths = [len(bill) for bill in tested["bills"]]
    twos = rows_with(lengths, 2)[: lengths.count(3)]
    found: dict[str, list] = {"own": [], "a random digit": [], "as far off": [], "the truth": []}
    for bill in twos + rows_with(lengths, 3) + rows_with(lengths, 4):
        # Take turns with the orders: the first order of bill 0, the second of bill 1, and so on.
        i = orders[bill][bill % len(orders[bill])]
        said, right = rows[i][2], sum(price for _, price in tested["bills"][bill])
        found["own"].append((i, said))
        if said == str(right):
            found["a random digit"].append((i, one_wrong_digit(said, rng)))
        elif said.isdigit() and (other := as_far_off(said, right)):
            found["as far off"].append((i, other))
            found["the truth"].append((i, str(right)))
    return found | {"practice": [(i, row[2]) for i, row in enumerate(fitted["rows"])][::3]}


def samples(tested: dict, own: list, count: int = 20) -> list:
    """Let Qwen answer the same question 20 times, drawing its digits at random.

    Returns the row number and, for each total it came up with, how often and its doubt.
    """
    found = []
    for first in range(0, len(own), 64):
        part = [i for i, _ in own[first : first + 64]]
        texts = [qwen.prompt(bill_of(tested, tested["rows"][i])) for i in part]
        said = qwen.reply([text for text in texts for _ in range(count)], batch=40, seed=first)
        for k, i in enumerate(part):
            totals: dict[str, list] = {}
            for text, logs in said[k * count : (k + 1) * count]:
                if text.isdigit():
                    totals.setdefault(text, [0, round(-sum(logs), 4)])[0] += 1
            found.append([i, [[total, *seen] for total, seen in totals.items()]])
    return found


def undecided(tested: dict) -> list[int]:
    """The rows of all bills that Qwen got right in one order and wrong in another."""
    seen: dict[int, set[bool]] = {}
    rows = [(i, row) for i, row in enumerate(tested["rows"]) if row[2].isdigit()]
    for _, row in rows:
        right = sum(price for _, price in tested["bills"][row[0]])
        seen.setdefault(row[0], set()).add(int(row[2]) == right)
    return [i for i, row in rows if len(seen[row[0]]) == 2]


def doubts_of(name: str, tested: dict) -> list[float]:
    """How much another model doubts the totals that Qwen wrote for these bills."""
    rows = [tested["rows"][i] for i in undecided(tested)]
    texts = [qwen.prompt(bill_of(tested, row), name=name) for row in rows]
    return [round(-sum(x), 4) for x in qwen.judge(texts, [row[2] for row in rows], name, batch=16)]


def without_bill(tested: dict) -> list[float]:
    """How much Qwen doubts each of these totals when there is nothing on the bill."""
    said = [tested["rows"][i][2] for i in undecided(tested)]
    logs = qwen.judge([qwen.prompt([])] * len(said), said, batch=16)
    return [round(-sum(x), 4) for x in logs]


def judged(work: dict[str, list], fitted: dict, tested: dict, name: str = qwen.MODEL) -> dict:
    """The doubt of one judge about every total."""
    found = {}
    for key, pairs in work.items():
        part = fitted if key == "practice" else tested
        texts = [qwen.prompt(bill_of(part, part["rows"][i]), name=name) for i, _ in pairs]
        logs = qwen.judge(texts, [total for _, total in pairs], name, batch=16) if pairs else []
        found[key] = [round(-sum(x), 4) for x in logs]
    return found


def rounded(work: dict[str, list], tested: dict) -> dict:
    """The same totals, read by judges with rounder and rounder weights."""
    from .w58 import TRIED, Rounded, round_weights

    found, work = {}, {key: pairs for key, pairs in work.items() if key != "practice"}
    for bits in TRIED:
        with Rounded(round_weights, bits):
            found[f"{bits} bits"] = judged(work, {}, tested)
        print(f"  {bits} bits", flush=True)
    return found


def others(tested: dict, own: list) -> dict:
    """Two rivals for Qwen's doubt: a smaller model's, and Qwen's own without the bill.

    We also let the smaller model add up one order of each bill, to see how well it can.
    """
    found = {"rows": undecided(tested), "no bill": without_bill(tested)}
    asked = [(row[0], row[1], bill_of(tested, row)) for row in (tested["rows"][i] for i, _ in own)]
    return found | {
        "smaller": doubts_of(qwen.SMALLER, tested),
        "smaller adds": ask(asked, name=qwen.SMALLER)["rows"],
    }


def pairs_that_line_up(tested: dict) -> list[tuple[int, ...]]:
    """Four rows for each pair: a wrong total, a right total of the same bill, and two other bills.

    All bills have three lines, and the prompts line up token by token. The two totals start with
    different digits. What Qwen writes for the third bill starts with the wrong digit too, and what
    it writes for the fourth with the right one. Whether these two totals are right doesn't matter.
    """
    tokenizer, _ = qwen.load()
    size = {thing: len(tokenizer(thing).input_ids) for thing in bills.SOLD}
    rows, rng, found = tested["rows"], random.Random(61), []
    alike: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        if len(row[1]) == 3 and row[2].isdigit():
            lines = [(size[thing], len(str(price))) for thing, price in bill_of(tested, row)]
            alike.setdefault((*lines, len(row[2])), []).append(i)
    right = {i: str(sum(p for _, p in tested["bills"][row[0]])) for i, row in enumerate(rows)}
    for some in alike.values():
        for good in (i for i in some if rows[i][2] == right[i]):
            for bad in (i for i in some if rows[i][0] == rows[good][0] and rows[i][2] != right[i]):
                others = [
                    [
                        i
                        for i in some
                        if rows[i][0] != rows[one][0] and rows[i][2][0] == rows[one][2][0]
                    ]
                    for one in (bad, good)
                ]
                if rows[bad][2][0] != rows[good][2][0] and all(others):
                    found.append((bad, good, *map(rng.choice, others)))
    return sorted(found)


def copied(tested: dict) -> dict:
    """Which first digit does Qwen write when we copy states from one order into another?"""
    pairs, names = [], []
    for rows in pairs_that_line_up(tested):
        prompts = [qwen.prompt(bill_of(tested, tested["rows"][i])) for i in rows]
        digits = inside.first_digits(inside.copy_states, prompts)
        names = list(digits)
        pairs.append([*rows, *digits.values()])
    found = inside.one_by_one(inside.copy_states, inside.RIGHT, inside.WRONG)
    found["chance"] = [[round(x, 3) for x in row] for row in found["chance"]]
    return {"copied": names, "map": found, "pairs": pairs}


def save(folder: Path) -> None:
    """Put everything that the five weeks need into one small file."""
    parts = ("asked", "probe", "work", "full", "samples", "others", "rounded", "larger", "judge")
    parts += ("inside",)
    names = ("practice", "home", "fresh", "renamed", "moves", *parts)
    kept = {name: torch.load(folder / f"{name}.pt", weights_only=False) for name in names}
    for name in ("practice", "home", "fresh", "renamed", "larger"):
        del kept[name]["states"]
    kept["home"] |= {"asked": kept.pop("asked"), "probe": kept.pop("probe")}
    kept["judges"] = {
        "work": kept.pop("work"),
        "doubt": {"32 bits": kept.pop("full"), **kept.pop("rounded")},
    }
    kept["others"]["larger"] = kept.pop("judge")
    text = json.dumps(kept, separators=(",", ":")).replace('"rows":', '\n"rows":')
    bills.ANSWERS.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--share", type=float, default=1.0, help="ask only this share of the bills")
    parser.add_argument("--larger", action="store_true", help="the larger model instead, 5 GB")
    parser.add_argument("--save", action="store_true", help="replace results/answers.json")
    options = parser.parse_args()
    if options.save and options.share < 1:
        parser.error("Only a full run can replace the answers that the guide uses.")
    folder = CACHE / f"{options.share:g}"
    folder.mkdir(parents=True, exist_ok=True)
    limit_memory()

    def part(name: str, make: Callable[[], object]):
        file = folder / f"{name}.pt"
        if not file.exists():
            began, half = time.time(), folder / f"{name}.{os.getpid()}.half"
            torch.save(make(), half)
            half.rename(file)  # so that a run that stops half way leaves no broken file
            print(f"{name}: {time.time() - began:.0f} s", flush=True)
        return torch.load(file, weights_only=False)

    if options.larger:
        part("larger", lambda: home(options.share, qwen.LARGER, two=400))
        tested = torch.load(folder / "home.pt", weights_only=False)
        part("judge", lambda: doubts_of(qwen.LARGER, tested))
    else:
        ask_the_small_ones(part, options.share)
    if options.save:
        save(folder)


def ask_the_small_ones(part: Callable, share: float) -> None:
    """Everything that Qwen2.5 and SmolLM2 have to do, one part after the other."""
    fitted = part("practice", lambda: practice(share))
    tested = part("home", lambda: home(share))
    part("fresh", lambda: fresh(fitted, tested, share))
    part("renamed", lambda: renamed(tested, share))
    part("moves", lambda: moves(tested, share))
    part("asked", lambda: asked_directly(tested))
    part("probe", lambda: probe(fitted, tested))
    work = part("work", lambda: for_judges(fitted, tested))
    part("full", lambda: judged(work, fitted, tested))
    part("samples", lambda: samples(tested, work["own"]))
    part("others", lambda: others(tested, work["own"]))
    part("rounded", lambda: rounded(work, tested))
    part("inside", lambda: copied(tested))


if __name__ == "__main__":
    main()
