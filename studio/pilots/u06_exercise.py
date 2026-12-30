"""Can a validation panel miss a large prediction error?

Implement fit_row and run python u06_exercise.py with Python 3.10+.
Only the standard library is needed.
"""

import math


def fit_row(features, error):
    """Return the shortest coefficient vector fitting this one noisy training row.

    Only the final row uses these features. Its target is error, so the dot
    product of features and the coefficients should be error when possible.
    A zero row cannot fit a nonzero error. Return one zero per feature in that
    case, and an empty sequence for no features. Inputs may have either sign.
    """
    raise NotImplementedError("Implement fit_row, then run this file again.")


def test_fit_row(fn):
    for features, error, want in [
        ([], 1, []),
        ([0, 0], 3, [0, 0]),
        ([2], -3, [-1.5]),
        ([3, 4], 5, [0.6, 0.8]),
        ([-1, 2, 2], 3, [-1 / 3, 2 / 3, 2 / 3]),
        ([1, 2], 0, [0, 0]),
    ]:
        got = fn(features, error)
        assert len(got) == len(features), "Return one coefficient per available feature."
        for x, y in zip(got, want, strict=True):
            assert math.isclose(x, y, abs_tol=1e-10), (
                f"{features}, target {error}: got {got}, expected {want}. Check the vector length."
            )
    print("All tests in test_fit_row passed!")


def compare(weak, error):
    # The first 63 coefficients match the signal exactly. Their errors are zero.
    print(f"\nRow 64 has a weak feature {weak} and training error {error}.")
    print("width   fitted extras                 train MSE   full risk   first four")
    for features in ([], [weak], [weak, 8]):
        extra = fit_row(features, error)
        prediction = sum(x * b for x, b in zip(features, extra, strict=True))
        train = (error - prediction) ** 2 / 64
        delta = [0.0] * 63 + list(extra)
        # Fair independent test signs cancel cross terms in expected squared error.
        full = sum(d**2 for d in delta)
        narrow = sum(d**2 for d in delta[:4])
        pair = ", ".join(f"{v:.6f}" for v in extra) or "none"
        print(f"{len(delta):5}   {pair:<25} {train:10.6f} {full:11.6f} {narrow:12.6f}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_fit_row(fit_row)
    compare(0.25, 1)
    compare(0.25, 0)
    # Try it yourself. What changes if the first extra column is stronger?
    compare(1, 1)
