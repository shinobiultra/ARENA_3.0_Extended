"""Offline checks for the W29, W30 and W52 course comparisons."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "blocks" / "B06" / "results"


def saved_count(summary: dict) -> int:
    """Recover a count only when W29/W30's three-decimal rate determines it."""
    n, rate = summary["n"], summary["rate"]
    if n == 0 and rate is None:
        return 0
    if 0 < n < 1000 and rate is not None and 0 <= rate <= 1:
        hits = round(n * rate)
        if round(hits / n, 3) == rate:
            return hits
    raise ValueError("Need a uniquely recoverable count from a small panel.")


def tables(n: int, place: int, other: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Smallest and largest overlap. Columns are both, place only, other only, neither."""
    if not (0 <= place <= n and 0 <= other <= n):
        raise ValueError("Both counts must come from the same panel of n rows.")

    def row(both: int) -> tuple[int, ...]:
        return both, place - both, other - both, n - place - other + both

    return row(max(0, place + other - n)), row(min(place, other))


def swaps(other: str) -> None:
    data = json.loads((RESULTS / "W29.json").read_text(encoding="utf-8"))
    models = json.loads((RESULTS / "W29_models.json").read_text(encoding="utf-8"))
    # B06 saves GPT-2's second fit with the cross-model comparison.
    panels = {
        0: data["readers"][0]["where"],
        1: models["GPT-2"]["seeds"]["1"]["trained on one word order"]["swaps"],
    }
    print("Two separate swaps per sentence. Did the answer to 'where' change?")
    print(
        f"Seed  Word order      N  Place  {other:>6}     Both / place only / {other} only / neither"
    )
    for seed, where in panels.items():
        for order in ("place last", "place first"):
            changes = where[order]["changes after another"]
            n = changes["place"]["n"]
            if changes[other]["n"] != n:
                raise ValueError("The swap panels must cover the same base sentences.")
            place, second = (saved_count(changes[key]) for key in ("place", other))
            low, high = tables(n, place, second)
            print(f"{seed:>4}  {order:11}  {n:3}  {place:5}  {second:6}     {low} to {high}")


class Panel(NamedTuple):
    total: int
    given: int
    wrong: int

    def savings(self, cost: float) -> float:
        """Expected cost saved per submitted prompt relative to reviewing every prompt."""
        return (self.given - cost * self.wrong) / self.total


def panel(reader: dict, ending: str) -> Panel:
    result = reader["endings"][ending]
    risk = result["wrong above the threshold"]
    return Panel(result["sentences"], risk["n"], saved_count(risk))


def mixture(plain: Panel, shifted: Panel, share: float, cost: float) -> float:
    """Reweight the two per-prompt means by how often prompts have each ending."""
    if not 0 <= share <= 1 or not 0 <= cost < np.inf:
        raise ValueError("Use a share in [0, 1] and a finite nonnegative error cost.")
    return (1 - share) * plain.savings(cost) + share * shifted.savings(cost)


def review(ending: str, share: float, cost: float) -> None:
    data = json.loads((RESULTS / "W30.json").read_text(encoding="utf-8"))
    print(f"Ending: {ending!r} on {share:.2%} of prompts. Review costs 1, an error costs {cost:g}.")
    print("Counts show forwarded / wrong / submitted. Savings are per 240 prompts.")
    print("Policy      Cutoff    Plain counts   Changed counts    Saved: plain  changed     mix")
    for name, reader in (("Base", data["readers"][0]), ("Varied", data["more varied training"])):
        plain, changed = panel(reader, "no ending"), panel(reader, ending)
        mix = mixture(plain, changed, share, cost)
        print(
            f"{name:10}  {reader['threshold']:.3f}    "
            f"{plain.given:4}/{plain.wrong:3}/{plain.total:3}    "
            f"{changed.given:4}/{changed.wrong:3}/{changed.total:3}        "
            f"{240 * plain.savings(cost):8.2f} {240 * changed.savings(cost):8.2f} {240 * mix:8.2f}"
        )
    print(f"{'Review all':56} {0:8.2f} {0:8.2f} {0:8.2f}")


def margins(power: int, move_offset: bool) -> dict[str, np.ndarray]:
    """Evaluate the same exact integer margins with three orders of float32 operations."""
    if not 0 <= power <= 47:
        raise ValueError("Use power 0 to 47 so every reference product fits exactly in float64.")
    offset = 2**power
    k = np.r_[-32:0, 1:33]
    h = np.column_stack((np.ones_like(k), k)).astype(np.float32)
    # Rows of weights are u_A and u_B. Keep the originals for the third calculation.
    weights = np.array(
        [[0, offset + 1], [0, offset]] if move_offset else [[offset, 1], [offset, 0]],
        dtype=np.float64,
    )
    a, b = weights.astype(np.float32)
    return {
        "exact": k,
        "two logits": (h @ a) - (h @ b),
        "cast then subtract": h @ (a - b),
        "subtract then cast": h @ (weights[0] - weights[1]).astype(np.float32),
    }


def precision(power: int, ties_to_a: bool) -> None:
    print("A wins on a tie." if ties_to_a else "B wins on a tie.")
    print("Power   Shared term   Method                k=1    Max error    Ties   Wrong / 64")
    for exponent in dict.fromkeys((18, power)):
        for moved, term in ((False, "constant"), (True, "times k")):
            runs = margins(exponent, moved)
            truth = runs.pop("exact")
            for name, values in runs.items():
                choice = values >= 0 if ties_to_a else values > 0
                error = np.abs(values - truth).max()
                wrong = np.count_nonzero(choice != (truth > 0))
                print(
                    f"{exponent:5}   {term:12}  {name:20}  {values[32]:4.0f} "
                    f"{error:12.0f} {np.count_nonzero(values == 0):7} {wrong:7}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    labs = parser.add_subparsers(dest="case", required=True)
    pair = labs.add_parser("swaps", help="W29: bound overlap between two single-word edits")
    pair.add_argument("--other", choices=("thing", "person"), default="thing")
    costs = labs.add_parser("review", help="W30: compare two fixed readers with full review")
    costs.add_argument("--ending", choices=("in the rain", "by accident"), default="in the rain")
    costs.add_argument("--share", type=float, default=0.02, help="fraction with the changed ending")
    costs.add_argument("--cost", type=float, default=5, help="error cost in units of one review")
    rounding = labs.add_parser("precision", help="W52: test equivalent readouts in float32")
    rounding.add_argument(
        "--power", type=int, default=27, help="log2 of the common scale (0 to 47)"
    )
    rounding.add_argument("--ties-to-a", action="store_true", help="send zero margins to A")
    args = parser.parse_args()
    if args.case == "swaps":
        swaps(args.other)
    elif args.case == "review":
        review(args.ending, args.share, args.cost)
    else:
        precision(args.power, args.ties_to_a)


if __name__ == "__main__":
    main()
