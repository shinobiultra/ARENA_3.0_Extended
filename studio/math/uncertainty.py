"""Five photos, four heads. An exact finite randomization exercise.

Python 3.10+ and the standard library only. Does not read the HTML or a model.
Run with no arguments, or for example:
    python uncertainty.py --signs=+++-- --copies 4 --drop-duplicate
    python uncertainty.py --json
    python uncertainty.py --self-test
"""

import json
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from itertools import product
from statistics import mean

# Constructed CAT-minus-DOG responses. No CLIP observations enter this example.
HEADS = {"A": "+++++", "B": "+++--", "C": "++--+", "D": "+++--"}
ASSIGNMENTS = tuple("".join(row) for row in product("+-", repeat=5))
MODES = ("fixed", "search", "absolute")


def signed_sum(pattern, signs):
    """Matching signs add one unit. Mismatches lose one unit."""
    different = sum(a != b for a, b in zip(pattern, signs, strict=True))
    return len(pattern) - 2 * different


def stats(signs, drop_duplicate=False):
    """Flip a complete photo vector together. Never shuffle heads independently."""
    if signs not in ASSIGNMENTS:
        raise ValueError("Choose exactly five signs, e.g. +++--")
    cols = list(HEADS.values())
    if drop_duplicate:
        cols.pop()
    scores = [signed_sum(col, signs) for col in cols]
    return (scores[0], max(scores), max(map(abs, scores)))


def census(drop_duplicate=False):
    """Sorted tail counts include the observed assignment and all ties."""
    rows = {s: stats(s, drop_duplicate) for s in ASSIGNMENTS}
    distributions = list(zip(*rows.values(), strict=True))
    return {
        sign: {
            mode: {
                "stat": observed,
                "tail": sum(value >= observed for value in draws),
                "total": len(rows),
            }
            for mode, observed, draws in zip(MODES, vals, distributions, strict=True)
        }
        for sign, vals in rows.items()
    }


def bootstrap():
    """Enumerate all ordered photo draws, with replacement, in the second toy."""
    views = ((2,), (-1, -1, -1))
    row_mean = mean(Fraction(x) for photo in views for x in photo)
    photo_scores = tuple(mean(map(Fraction, photo)) for photo in views)
    draws = Counter(mean(pair) for pair in product(photo_scores, repeat=2))
    return row_mean, mean(photo_scores), draws


def wrong_reference(copies):
    """Deliberately invalid independence assumption at the all-positive endpoint."""
    if copies not in (1, 2, 4):
        raise ValueError("Use 1, 2, or 4 copies")
    return Fraction(len(set(HEADS.values())), 2 ** (5 * copies))


def self_test():
    panel = census()
    assert len(panel) == 32
    assert panel == census(drop_duplicate=True)
    assert [r["tail"] for r in panel["+++++"].values()] == [1, 3, 6]
    for sign, row in panel.items():
        # A second calculation derives all three statistics by a direct dot product.
        numbers = {"+": 1, "-": -1}
        sums = [
            sum(numbers[s] * numbers[x] for s, x in zip(sign, h, strict=True))
            for h in HEADS.values()
        ]
        check = [sums[0], max(sums), max(abs(v) for v in sums)]
        assert check == [t["stat"] for t in row.values()]
    # The search statistic has an exact null distribution. Every attainable
    # cutoff must give a rejection probability no greater than the cutoff.
    for mode in MODES:
        counts = [result[mode]["tail"] for result in panel.values()]
        for cutoff in range(33):
            assert sum(n <= cutoff for n in counts) <= cutoff
    # Ignoring the search, every selected column at its own maximum has p=1/32.
    naive = sum(row["search"]["stat"] == 5 for row in panel.values())
    valid = sum(row["search"]["tail"] / 32 <= 0.05 for row in panel.values())
    assert (naive, valid) == (3, 0)
    assert wrong_reference(2) == Fraction(3, 1024)
    rows, photos, draws = bootstrap()
    assert (rows, photos) == (Fraction(-1, 4), Fraction(1, 2))
    assert draws == {Fraction(-1): 1, Fraction(1, 2): 2, Fraction(2): 1}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--signs", choices=ASSIGNMENTS, metavar="+++++", default="+++++"
    )
    parser.add_argument("--copies", type=int, default=2, choices=(1, 2, 4))
    parser.add_argument("--drop-duplicate", action="store_true", help="omit head D")
    parser.add_argument(
        "--json", action="store_true", help="all assignments, all tests"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if not __debug__:
            raise RuntimeError("Run self-tests without -O.")
        self_test()
        print(
            "PASS: exact tails, duplicate control, false selection, paired bootstrap."
        )
        return
    panel = census(args.drop_duplicate)
    if args.json:
        print(json.dumps(panel, indent=2))
        return
    print("Constructed data. One independent fair assignment per photo.")
    print("Observed signs", args.signs, "views per photo", args.copies)
    for mode, row in panel[args.signs].items():
        n = row["tail"]
        print(f"{mode:>9}   score {row['stat']:>2}   tail {n:>2}/32 = {n / 32:.3%}")
    print("Diagnostic for +++++ with a positive search only:")
    print(
        "   Correct photo tail 3/32. Treating copies as independent gives",
        wrong_reference(args.copies),
    )
    print("   Naively testing the winner at 5% rejects on 3/32 assignments.")
    print("   The search test at 5% rejects on 0/32 assignments.")
    rows, photos, draws = bootstrap()
    print("Separate bootstrap toy. Per-view mean", rows, "per-photo mean", photos)
    for value, count in sorted(draws.items()):
        print(f"   Bootstrap mean {value!s:>3}    probability {count}/4")


if __name__ == "__main__":
    main()
