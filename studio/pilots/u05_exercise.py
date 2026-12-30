"""Two classifiers, one scene. What changes if we swap only its ID?

Implement weights and run python u05_exercise.py with Python 3.10+.
Only the standard library is needed.
"""

import math


def weights(n, scale, penalty):
    """Return (cue weight w, positive scene's ID weight b) for n training scenes.

    The cue and label are each +1 or -1 and always agree. Each scene also has
    its own one-hot feature with value scale. By symmetry its weight is label*b.
    Minimize n*(1 - w - scale*b)**2 + penalty*(w**2 + n*b**2).
    A fresh ID has weight zero. Use the same function for scale=0 (cue alone).
    """
    raise NotImplementedError("Implement weights, then run this file again.")


def test_weights(fn):
    for n, s, lam in [(4, 0, 2), (2, 1, 1), (12, 3, 4), (7, 0.5, 0.25)]:
        w, b = fn(n, s, lam)
        residual = 1 - w - s * b
        assert math.isclose(n * residual, lam * w, abs_tol=1e-10), (
            f"Check the derivative in w at n={n}, scale={s}. Use the sum of errors."
        )
        assert math.isclose(s * residual, lam * b, abs_tol=1e-10), (
            f"Check the derivative in b at n={n}, scale={s}. There are n separate ID weights."
        )
    print("All tests in test_weights passed!")


def compare(scale):
    w, b = weights(64, scale, 16)
    print(f"\nID scale {scale}, cue weight {w:.6f}, ID weight for a positive scene {b:.6f}")
    print(f"One +0.5 cue with its own ID scores {0.5 * w + scale * b:+.6f}.")
    print(f"The same cue with a negative ID scores {0.5 * w - scale * b:+.6f}.")
    for name, match in (("own", 1), ("fresh", 0), ("opposite", -1)):
        correct = 0
        for scene in range(64):
            y = 1 if scene % 2 == 0 else -1
            cue = y * (0.5 if scene < 32 else 1.5)
            score = w * cue + scale * (match * y * b)
            prediction = 1 if score >= 0 else -1
            correct += prediction == y
        print(f"{name:>8} ID: {correct}/64 correct")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_weights(weights)
    compare(0)
    compare(16)
    # Try it yourself. Which cue magnitudes survive at an intermediate ID scale?
    compare(8)
