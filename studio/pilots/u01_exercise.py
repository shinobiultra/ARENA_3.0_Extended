"""One token against nine. Can repacking the same tokens change a gradient?

Predict which reduction follows one concatenated batch. Implement gradients
and run python u01_exercise.py. Python 3.10+ and the standard library suffice.
"""

import math


def gradients(batches):
    """Return (mean over valid tokens, mean of nonempty batch means).

    Each batch holds token derivatives. None marks padding, 0 is a real derivative.
    Ignore empty batches. Return (None, None) if every token is masked.
    """
    raise NotImplementedError("Implement gradients, then run this file again.")


def test_gradients(fn):
    for batches, want in [
        ([[0, 3], [None, -3], []], (0, -0.75)),
        ([[None], [0, 1, None], [3, 5]], (2.25, 2.25)),
        ([[None], [], [0]], (0, 0)),
        ([[], [None]], (None, None)),
    ]:
        got = fn(batches)
        assert len(got) == 2, "Return one result per reduction."
        for label, x, y in zip(("token", "batch"), got, want, strict=True):
            ok = x is None if y is None else x is not None and math.isclose(x, y, abs_tol=1e-10)
            assert ok, f"{label} mean for {batches}: got {x}, expected {y}. Check masks and zeros."
    print("All tests in test_gradients passed!")


def compare(split):
    # For label 0, the derivative of binary cross-entropy is x * sigmoid(w*x).
    features = [20.0] + [0.0] * 9
    print(f"\n{split} + {10 - split} valid tokens. The first feature is {features[0]}.")
    print("step    reduction    gradient       moment        weight")
    for mode in ("token", "batch", "concatenated"):
        weight = moment = 0.0
        for step in (1, 2):
            slopes = [x / (1 + math.exp(-weight * x)) for x in features]
            first = slopes[:split] + [None] * (9 - split)
            by_token, by_batch = gradients([first, slopes[split:]])
            reference = sum(slopes) / len(slopes)
            g = {"token": by_token, "batch": by_batch, "concatenated": reference}[mode]
            moment = 0.9 * moment + 0.1 * g
            weight -= 0.1 * moment
            print(f"{step:4} {mode:>13} {g:11.7f} {moment:12.8f} {weight:13.8f}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_gradients(gradients)
    compare(1)
    compare(5)
    # Try it yourself. How much does the first token count now?
    compare(2)
