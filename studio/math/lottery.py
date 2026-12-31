"""Which total wins? Practice conditional probability with two possible totals.

Run "python lottery.py 40 20" for a new pair of whole percentages, or
"python lottery.py --check" to test every slider setting. No model or packages needed.
"""

from argparse import ArgumentParser
from fractions import Fraction
from sys import stdin


def share(numerator, denominator):
    """Conditioning on an impossible event has no numerical answer."""
    return Fraction(numerator, denominator) if denominator else None


def lottery(p, q):
    """Return one-throw counts and the two final distributions for integer percents.

    Counts are ordered A only, B only, both, neither. Each distribution contains
    P(A), P(B), P(neither) and P(A | exactly one). None marks an undefined value.
    """
    if any(type(x) is not int or not 0 <= x <= 100 for x in (p, q)):
        raise ValueError("Use two whole percentages from 0 to 100.")
    a = p * (100 - q)
    b = (100 - p) * q
    both = p * q
    neither = (100 - p) * (100 - q)

    tickets = max(100, p + q)
    scale = (
        Fraction(p, tickets),
        Fraction(q, tickets),
        Fraction(tickets - p - q, tickets),
        share(p, p + q),
    )
    accepted = 10_000 - both
    reroll = (share(a, accepted), share(b, accepted), share(neither, accepted), share(a, a + b))
    return (a, b, both, neither), scale, reroll


def check():
    """Exhaust all slider settings, comparing counts against relative odds."""
    if not __debug__:
        raise RuntimeError("Run --check without -O so assertions are active.")
    for p in range(101):
        for q in range(101):
            counts, scale, reroll = lottery(p, q)
            a, b, both, neither = counts
            assert sum(counts) == 10_000 and min(counts) >= 0
            assert a + both == p * 100 and b + both == q * 100
            assert neither + a + b == 10_000 - p * q
            assert sum(scale[:3]) == 1
            assert scale[0] * q == scale[1] * p
            assert scale[2] == max(0, 1 - Fraction(p + q, 100))
            assert scale[3] == share(scale[0], 1 - scale[2])
            if p == q == 100:
                assert reroll == (None,) * 4
                continue
            assert sum(reroll[:3]) == 1
            assert reroll[3] == share(reroll[0], 1 - reroll[2])
            if 100 in (p, q):
                assert reroll[0] == (p == 100) and reroll[1] == (q == 100)
            else:
                # The W56 odds formula is a separate derivation for inputs below 100%.
                odds = (Fraction(p, 100 - p), Fraction(q, 100 - q), Fraction(1))
                assert reroll[:3] == tuple(x / sum(odds) for x in odds)
            if p and q and p != q:
                assert (reroll[3] - scale[3]) * (p - q) > 0
            else:
                assert reroll[3] == scale[3]
    assert lottery(0, 0)[2] == (0, 0, 1, None)
    print("All 10,201 pairs passed, including zero and certain outcomes.")


def display(x):
    return "undefined" if x is None else f"{x} ({float(x):.2%})"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("p", type=int, nargs="?", default=70, help="A's confidence in percent")
    parser.add_argument("q", type=int, nargs="?", default=40, help="B's confidence in percent")
    parser.add_argument("--check", action="store_true", help="check the full grid of inputs")
    args = parser.parse_args()
    if args.check:
        check()
        return
    try:
        counts, scale, reroll = lottery(args.p, args.q)
    except ValueError as error:
        parser.error(str(error))
    print(f"One bill. A starts at {args.p}%, B at {args.q}%.")
    print("Given a winner, which rule picks A more often? Predict before reading on.")
    if stdin.isatty():
        input("Press Enter when you are ready to compare. ")
    a, b, both, neither = counts
    print(f"\nOne throw, 10,000 equally likely pairs\nA only {a:,}    B only {b:,}    "
          f"Both {both:,}    Neither {neither:,}")
    print(f"Reroll double wins. Keep {10_000 - both:,} outcomes, including {neither:,} with no winner.")
    print(f"Conditioning on a winner leaves {a + b:,} outcomes.")
    print(f"\n{'Outcome':<22}{'Scale together':>22}{'Reroll doubles':>22}")
    for name, s, r in zip(("A", "B", "Neither", "A given one winner"), scale, reroll):
        print(f"{name:<22}{display(s):>22}{display(r):>22}")
    if not a + b:
        print("The reroll rule never finishes." if both else "Neither lottery has a winner.")
    print("\nTry swapping the scores. What changes?")


if __name__ == "__main__":
    main()
