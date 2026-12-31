"""W46 · How much can seven switches cost?  Standard library, Python 3.10+.

Use python3 delta.py --help for the experiments. The eight signs are synthetic.
The aggregate case uses Visual Sparse Steering, v3, Table 3, CIFAR-100.
https://arxiv.org/pdf/2506.01247v3#page=8
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

# Each position is a fixed sign. A one means the saved answer was correct.
STEER = "11010010"
PLAIN = "00111100"
GATE_A = "SSSSPPPP"


@dataclass(frozen=True)
class Comparison:
    weight: int
    coverage_a: int
    coverage_b: int
    hits_a: int
    hits_b: int
    switches: int
    losses: int
    repairs: int

    @property
    def gap(self) -> Fraction:
        """Absolute difference between the two weighted accuracies."""
        return Fraction(abs(self.hits_b - self.hits_a), self.weight)


def compare(gate_b: str, first_weight: int = 1) -> Comparison:
    """Compare B to A on a common distribution over the eight image IDs."""
    if len(gate_b) != 8 or set(gate_b) - set("SP"):
        raise ValueError("Give eight routes, each S or P.")
    if first_weight < 1:
        raise ValueError("The weight of sign 1 must be positive.")
    ca = cb = hits_a = hits_b = switches = losses = repairs = 0
    for i, (a, b, s, p) in enumerate(zip(GATE_A, gate_b, STEER, PLAIN, strict=True)):
        w = first_weight if i == 0 else 1
        left = s if a == "S" else p
        right = s if b == "S" else p
        ca += w * (a == "S")
        cb += w * (b == "S")
        hits_a += w * int(left)
        hits_b += w * int(right)
        switches += w * (a != b)
        losses += w * (left == "1" and right == "0")
        repairs += w * (left == "0" and right == "1")
    return Comparison(first_weight + 7, ca, cb, hits_a, hits_b, switches, losses, repairs)


def bounds(n: int, hits: int, switches: int) -> tuple[int, int]:
    """Sharp count bounds before learning which rows switch or their other outcomes."""
    if not (0 <= hits <= n and 0 <= switches <= n):
        raise ValueError("Hits and switches must lie between 0 and the panel size.")
    return max(0, hits - switches), min(n, hits + switches)


def check() -> None:
    """Exhaust small panels, then every B policy in both versions of the sign task."""
    if not __debug__:
        raise SystemExit("Run --check without -O so the assertions execute.")
    for n in range(1, 7):
        for hits in range(n + 1):
            # Relabel rows so the first 'hits' outcomes were right.
            for count in range(n + 1):
                attainable = set()
                for mask in range(1 << n):
                    if mask.bit_count() == count:
                        kept = hits - (mask & ((1 << hits) - 1)).bit_count()
                        attainable.update(range(kept, kept + count + 1))
                lo, hi = bounds(n, hits, count)
                assert attainable == set(range(lo, hi + 1))
    found = []
    for weight in (1, 9):
        for letters in product("SP", repeat=8):
            b = "".join(letters)
            r = compare(b, weight)
            assert abs(r.coverage_b - r.coverage_a) <= r.switches
            assert r.hits_b - r.hits_a == r.repairs - r.losses
            assert 0 <= r.gap <= Fraction(r.repairs + r.losses, r.weight)
            assert r.repairs + r.losses <= r.switches <= r.weight
            if (
                weight == 1
                and r.coverage_a == r.coverage_b
                and r.hits_a - r.hits_b == r.switches == 4
            ):
                found.append(b)
    assert found == ["PPSSSSPP"]
    assert compare(GATE_A) == Comparison(8, 4, 4, 5, 5, 0, 0, 0)
    assert compare("PPPPSSSS") == Comparison(8, 4, 4, 5, 3, 8, 4, 2)
    assert compare("PSSSPPPP", 9).gap == Fraction(9, 16)
    assert bounds(10_000, 6463, 7) == (6456, 6470)
    assert 6456 - 6427 == 29
    # In points, allow 0.005 each for two accuracies and one coverage.
    assert Fraction("0.36") - Fraction("0.07") - 3 * Fraction("0.005") == Fraction("0.275")
    print("Passed. Sharp count intervals, 512 gate comparisons, tables and rounding.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="W46 · Audit a switch between two frozen predictions."
    )
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--check", action="store_true", help="run the arithmetic checks")
    case.add_argument(
        "--paper", action="store_true", help="reveal the conditional paper calculation"
    )
    case.add_argument("--gate", help="routes for signs 1 to 8, e.g. SSSSPPPP (steered S, plain P)")
    parser.add_argument("--heavy", action="store_true", help="give sign 1 weight 9 in both gates")
    args = parser.parse_args()
    if args.heavy and args.gate is None:
        parser.error("--heavy modifies a --gate comparison")
    if args.check:
        check()
    elif args.paper:
        lo, hi = bounds(10_000, 6463, 7)
        print("Assume 10,000 identical, equally weighted IDs with frozen predictions.")
        print(f"From 6,463 hits, seven switches permit {lo:,} to {hi:,} hits.")
        print(f"The printed 6,427 is {lo - 6427} below the minimum. Obtain the paired logs.")
    elif args.gate is not None:
        gate = args.gate.upper()
        try:
            r = compare(gate, 9 if args.heavy else 1)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"A {GATE_A}   B {gate}   Total weight {r.weight}")
        print(
            f"Steered weight {r.coverage_a} → {r.coverage_b}. Correct weight {r.hits_a} → {r.hits_b}."
        )
        print(f"Switched weight {r.switches}. Lost {r.losses}. Repaired {r.repairs}.")
        print(f"Absolute accuracy gap {r.gap} ({float(r.gap):.2%}).")
    else:
        print("Predict first. Can seven route changes alone cost 36 correct answers?")
        print("Assume 10,000 equally weighted images with both predictions frozen.")
        print("After predicting, run --paper. For the second task, change --gate SSSSPPPP.")
        print(f"Correctness by sign   S {STEER}   P {PLAIN}. Run --help for options.")


if __name__ == "__main__":
    main()
