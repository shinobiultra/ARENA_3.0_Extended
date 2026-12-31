"""When two runs get 141 questions right each, how many do they share?

Run with Python 3.10+ and the standard library. No model or downloads required.
    python overlap.py --guess 70
    python overlap.py --guess 120 --rule-share 0.6
    python overlap.py --reveal
    python overlap.py --check

The default output is hypothetical. --reveal counts recorded outcomes from an
offline CPU replay of ARENA W54. It does not rerun GPT-2 or estimate causation.
"""

import argparse
from fractions import Fraction

# Source: W54's 240 two-ways prompts in task order, 60 per task. Each hex digit
# is one prompt. Add 1 for intact success, 2 without the five induction heads,
# 4 without the five function-vector heads and 8 without the nine distinct heads.
# Each bit compares the next-token argmax to the single-token correct answer.
# GPT-2 Small 607a30d783dfa663caf39e06633721c8d4cfcd7e, float32 CPU, batch 10.
# Means over 16 Pile texts at each position. Same prompts in all four runs.
OUTCOMES = {
    "comparative": "105577771361537311773030323731475270517075221371702041735105",
    "ing": "733737177777377702740303077010674776047370377730772735343200",
    "next": "f7470777347037754474c7c4541777677477770704747707550474f54754",
    "plural": "057777037021700171731032137773475717301737713557573763755773",
}
# W54_compare outer columns, from 'looked up'/'average' and 'few-shot'.
# Each pair gives rates without induction heads and without function-vector heads.
LOOKUP = (Fraction(77, 480), Fraction(398, 480))
RULE = (Fraction(154, 240), Fraction(20, 240))
N, A, B = 240, 141, 141


def bounds(n, a, b):
    """Integer bounds on the number right in both single-removal runs."""
    if not all(type(v) is int and 0 <= v <= n for v in (n, a, b)):
        raise ValueError("Counts must be whole numbers from zero to the sample size.")
    return max(0, a + b - n), min(a, b)


def table(n, a, b, x):
    """Rows are A right/wrong. Columns are B right/wrong."""
    lo, hi = bounds(n, a, b)
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"Choose a whole number between {lo} and {hi}.")
    return ((x, a - x), (b - x, n - a - b + x))


def mixture(r):
    """Assume the same rule share in both runs and unchanged outer-column rates."""
    if not 0 <= r <= 1:
        raise ValueError("Choose a rule share between zero and one.")
    return tuple((1 - r) * p + r * q for p, q in zip(LOOKUP, RULE, strict=True))


def crossover():
    """The first line rises, the second falls. Their lower value peaks at equality."""
    gap = LOOKUP[1] - LOOKUP[0]
    return gap / (gap + RULE[0] - RULE[1])


def recount(digits):
    """Return exact counts from paired observations, preserving the prompt IDs."""
    clean, a, b, joint = (
        {i for i, code in enumerate(digits) if int(code, 16) & bit} for bit in (1, 2, 4, 8)
    )
    lost = (a & b) - joint
    return len(clean), len(a), len(b), len(joint), len(a & b), len(lost), len(clean & lost)


def check():
    """Enumerate possible pairs of success sets on small universes independently."""
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    for n in range(7):
        feasible = {}
        for a in range(1 << n):
            for b in range(1 << n):
                key = (a.bit_count(), b.bit_count())
                feasible.setdefault(key, set()).add((a & b).bit_count())
        for (a, b), actual in feasible.items():
            lo, hi = bounds(n, a, b)
            assert actual == set(range(lo, hi + 1))
    for x in range(N + 1):
        try:
            ((ab, a), (b, neither)) = table(N, A, B, x)
        except ValueError:
            assert x < 42 or x > 141
        else:
            assert min(ab, a, b, neither) >= 0
            assert ab + a == A and ab + b == B and ab + a + b + neither == N
    assert all(len(s) == 60 for s in OUTCOMES.values())
    assert recount("".join(OUTCOMES.values())) == (170, A, B, 4, 96, 94, 89)
    first, second = mixture(crossover())
    assert first == second and first < Fraction(A, N)
    print("All checks passed for the bounds, table, replay and fixed mixture.")


def percent(value):
    """Round a nonnegative rational percentage half up, as on the page."""
    hundredths = int(value * 10_000 + Fraction(1, 2))
    return f"{hundredths // 100}.{hundredths % 100:02d}%"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--guess", type=int, default=70, help="Hypothetical overlap count")
    parser.add_argument(
        "--rule-share", type=Fraction, default=Fraction(1, 2), help="0 to 1, e.g. 0.4 or 2/5"
    )
    parser.add_argument(
        "--reveal", action="store_true", help="Show the paired counts and mixture limit"
    )
    parser.add_argument(
        "--check", action="store_true", help="Run the independent arithmetic checks"
    )
    args = parser.parse_args()
    if args.check:
        check()
        return
    try:
        rows = table(N, A, B, args.guess)
        rates = mixture(args.rule_share)
    except ValueError as exc:
        parser.error(str(exc))
    print("A removes induction heads. B removes function-vector heads.")
    print("Hypothetical pairing. Bounds", bounds(N, A, B))
    print("             B right  B wrong  total")
    for title, (yes, no) in zip(("A right", "A wrong"), rows, strict=True):
        print(f"{title:<12}{yes:8}{no:9}{yes + no:7}")
    print(f"{'Total':<12}{B:8}{N - B:9}{N:7}")
    print(
        f"Rule share {percent(args.rule_share)} predicts A {percent(rates[0])}, B {percent(rates[1])}."
    )
    if args.reveal:
        print(
            "\nRecorded counts. AB means right separately in A and B. J removes both groups at once."
        )
        print(
            "Lost means right in A and B, wrong in J. Clean means also right intact among those losses."
        )
        print("Task           Intact     A     B     J    AB  Lost Clean")
        for task, digits in {**OUTCOMES, "Total": "".join(OUTCOMES.values())}.items():
            print(f"{task:<15}" + "".join(f"{n:6}" for n in recount(digits)))
        r = crossover()
        print(
            f"Best shared rule fraction {float(r):.4%} gives {float(mixture(r)[0]):.4%} in both runs."
        )
        print(
            "That bound assumes the outer rates transfer and both interventions keep the same mix."
        )
        for label, p, q in zip(("A", "B"), LOOKUP, RULE, strict=True):
            required = (Fraction(A, N) - p) / (q - p)
            print(
                f"With separate shares, {label} reaches {A}/{N} at {float(required):.4%} rule use."
            )


if __name__ == "__main__":
    main()
