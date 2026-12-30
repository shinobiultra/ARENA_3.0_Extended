"""One photo, two captions. Run python u07.py --check with only the standard library.

A says "Two swans swim beside a pier." B says "Swans." Three judges pick A,
one picks B. Predict how often the fitted policy samples A before running.

For one fixed pair we use equations 6 and 7 of Rafailov et al. (2023),
https://arxiv.org/abs/2305.18290. These votes and captions are invented.
"""

import argparse
from fractions import Fraction
from math import exp, isclose, isfinite, log, log1p


def softmax_a(z):
    """Probability of A for the two logits (z, 0)."""
    t = exp(-abs(z))
    return 1 / (1 + t) if z >= 0 else t / (1 + t)


def log_odds(p):
    if not 0 < p < 1:
        raise ValueError("Both choices must have positive probability.")
    return log(p) - log1p(-p)


def loss(z, q, beta, votes):
    """Mean negative log likelihood for a fraction votes of wins for A."""
    s = beta * (z - log_odds(q))
    # Cross-entropy written without taking the logarithm of a rounded zero.
    return (1 - votes) * max(s, 0) + votes * max(-s, 0) + log1p(exp(-abs(s)))


def fit(q, beta, votes):
    """Find the minimizing logit by bisecting the derivative. No odds formula here."""
    offset = log_odds(q)
    if beta <= 0 or not isfinite(beta) or not 0 <= votes <= 1:
        raise ValueError("Use finite beta > 0 and a vote fraction in [0, 1].")
    if votes in (0, 1):
        return None  # The loss has no finite minimum in this case.

    def slope(z):
        return beta * (softmax_a(beta * (z - offset)) - votes)

    low, high = -1.0, 1.0
    while slope(low) > 0:
        low *= 2
    while slope(high) < 0:
        high *= 2
    for _ in range(80):
        mid = (low + high) / 2
        if slope(mid) < 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def check():
    # At beta = 1, use rational arithmetic all the way to the final probability.
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    for q, expected in [(Fraction(1, 10), Fraction(1, 4)), (Fraction(2, 5), Fraction(2, 3))]:
        odds = q / (1 - q) * 3
        assert odds / (1 + odds) == expected
        assert isclose(softmax_a(fit(float(q), 1, 0.75)), expected, abs_tol=1e-12)

    for q in (0.10, 0.40):
        for beta in (0.5, 1, 2):
            for votes in (0.25, 0.5, 0.75):
                z = fit(q, beta, votes)
                # Compare the optimizer with the inverse of the vote model.
                predicted_odds = q / (1 - q) * (votes / (1 - votes)) ** (1 / beta)
                assert isclose(exp(z), predicted_odds, rel_tol=1e-12)
                for step in (-0.01, 0.01):
                    assert loss(z, q, beta, votes) < loss(z + step, q, beta, votes)
                if votes == 0.5:
                    assert isclose(softmax_a(z), q, abs_tol=1e-12)
            for votes, direction in [(0, -1), (1, 1)]:
                assert fit(q, beta, votes) is None
                assert loss(direction * 8, q, beta, votes) < loss(direction * 4, q, beta, votes)
    for q in (0, 1):
        try:
            fit(q, 1, 0.75)
        except ValueError:
            continue
        raise AssertionError("A missing reference action passed the support check.")
    assert isclose(softmax_a(log(3)), 0.75)
    print("Checks passed for 18 interior fits, 12 unanimous cases and both support failures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="also verify the worked predictions")
    args = parser.parse_args()
    print("Three votes for A, one for B. Columns show the probability of sampling A.")
    print("Reference   beta   odds formula   softmax fit   fixed rewards")
    for q in (0.10, 0.40):
        for beta in (0.5, 1, 2):
            odds = q / (1 - q) * 3 ** (1 / beta)
            p = softmax_a(fit(q, beta, 0.75))
            fixed = softmax_a(log(3) / beta)  # fixed rewards log(3) and 0, no reference
            print(f"{q:9.2f} {beta:6g} {odds / (1 + odds):14.6f} {p:13.6f} {fixed:15.6f}")

    print("\nReference 0.10, beta 1. Change only the votes.")
    for wins in range(5):
        z = fit(0.10, 1, wins / 4)
        result = (
            f"{softmax_a(z):.6f}" if z is not None else f"tends to {wins // 4}, no finite optimum"
        )
        print(f"A wins {wins}/4 -> {result}")

    print("\nOnly A and B face each other. Reference (A, B, C) = (0.09, 0.81, 0.10), beta 1.")
    for a, b, c in [(0.20, 0.60, 0.20), (0.10, 0.30, 0.60)]:
        predicted = softmax_a(log(a / 0.09) - log(b / 0.81))
        assert isclose(a + b + c, 1) and isclose(predicted, 0.75)
        print(f"Policy {(a, b, c)} predicts vote share {predicted:.2f} for A.")
    if args.check:
        check()


if __name__ == "__main__":
    main()
