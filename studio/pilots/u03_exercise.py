"""Two gradients 1,000 times apart. How far apart are the first Adam steps?

Implement adam and run python u03_exercise.py with Python 3.10+.
Only the standard library is needed.
"""

import math

LR = 0.001
B1, B2 = 0.9, 0.999


def adam(gradients, eps):
    """Return (final weight, step count) for one scalar coordinate, starting at zero.

    Use exponential moving averages of g and g squared, both initially zero.
    Correct each average for its zero start by dividing by 1 - beta**step.
    Divide the corrected first moment by sqrt(corrected second moment) + eps.
    Subtract LR times this ratio. Skip None entirely, count a measured zero.
    """
    raise NotImplementedError("Implement adam, then run this file again.")


def test_adam(fn):
    for grads, eps, target, ticks in [
        ([None], 0.1, 0, 0),
        ([-1e-9, 1e-9], 3e-9, LR * 18 / 76, 2),
        ([0, 0], 0.5, 0, 2),
        ([-2, None, -2], 1, 2 * LR * 2 / 3, 2),
        ([1, 0], 1, -LR * (0.5 + (9 / 19) / (math.sqrt(B2 / (1 + B2)) + 1)), 2),
        ([0, -1], 0.1, LR * (10 / 19) / (math.sqrt(1 / (1 + B2)) + 0.1), 2),
    ]:
        weight, steps = fn(grads, eps)
        assert steps == ticks, f"Check the clock for {grads}. Only None skips an update."
        assert math.isclose(weight, target, abs_tol=1e-12), (
            f"{grads}, epsilon={eps}: got {weight}, expected {target}. Check correction and epsilon."
        )
    print("All tests in test_adam passed!")


def compare(eps):
    small, large = 1e-8, 1e-5
    print(f"\nepsilon = {eps:g}. Only the gradient sequence changes within this table.")
    print("gradients                 steps          weight      weight × first input")
    for grads in ([small], [large], [small, -small], [small, None], [small, 0]):
        weight, steps = adam(grads, eps)
        print(f"{grads!s:<25} {steps:5} {weight:15.10f} {weight * grads[0]:25.6g}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_adam(adam)
    compare(1e-8)
    # Try it yourself. Keep both gradients fixed and change only epsilon.
    compare(1e-6)
