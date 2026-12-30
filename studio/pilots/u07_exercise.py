"""Three votes for a long caption, one for a short one. Which gets sampled?

Implement probability and run python u07_exercise.py with Python 3.10+.
Only the standard library is needed.
"""

import math


def probability(reference, votes, beta):
    """Return the fitted sampling probability of caption A, or None for unanimous votes.

    The reference gives A probability q in (0, 1). The vote fraction v is in [0, 1].
    For 0 < v < 1 and beta > 0, choose p so the predicted vote share is v.
    The model predicts sigmoid(beta * (log_odds(p) - log_odds(q))), where
    sigmoid(z) = 1 / (1 + exp(-z)) and log_odds(p) = log(p / (1 - p)).
    Return None at either endpoint of v because we require a finite logit.
    """
    raise NotImplementedError("Implement probability, then run this file again.")


def test_probability(fn):
    for q, v, beta, want in [
        (0.2, 0.5, 2, 0.2),
        (0.5, 0.2, 2, 1 / 3),
        (0.8, 1 / 3, 0.5, 0.5),
        (0.6, 0.8, 1, 6 / 7),
    ]:
        got = fn(q, v, beta)
        assert got is not None and math.isclose(got, want, abs_tol=1e-10), (
            f"q={q}, votes={v}, beta={beta}: got {got}, expected {want}. "
            "Which quantity do you divide by beta?"
        )
    for v in (0, 1):
        assert fn(0.3, v, 1) is None, "Handle both unanimous votes before taking logarithms."
    print("All tests in test_probability passed!")


def compare(beta):
    print(f"\nbeta = {beta}. Three judges out of four prefer A in the first two rows.")
    print("reference  votes for A   fitted P(A)    recovery of vote share")
    for votes in (0.75, 0.5, 0.25):
        for q in (0.10, 0.40):
            p = probability(q, votes, beta)
            score = beta * (math.log(p / (1 - p)) - math.log(q / (1 - q)))
            recovered = 1 / (1 + math.exp(-score))
            print(f"{q:9.2f} {votes:12.2f} {p:13.6f} {recovered:25.6f}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_probability(probability)
    compare(1)
    # Try it yourself. Keep the references and votes fixed and vary beta.
    compare(0.5)
    compare(2)
