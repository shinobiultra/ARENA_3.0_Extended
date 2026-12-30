"""When can the readout hide a patch? Predict before running the four blocks.

Implement changes and run python u04_exercise.py with Python 3.10+.
Only the standard library is needed.
"""

import math


def changes(x, patch, layout, eps):
    """Return two signed changes of feature 1 (Python index 0), patched minus original.

    Add patch elementwise to x once. Run each input through four zero-branch
    blocks. In 'pre' the block is x + F(LN(x)), in 'post' it is LN(x + F(x)).
    F always returns zeros. Record feature 1 after the fourth block and again
    after a final LN. LayerNorm (LN) subtracts the mean across features and
    divides by sqrt(population variance + eps), with no learned scale or bias.
    """
    raise NotImplementedError("Implement changes, then run this file again.")


def test_changes(fn):
    # For a centered pair (-a, a), one LN turns 1/a² into 1 + eps/a².
    for eps, raw, final in [
        (3, 1 / 11, 1 / math.sqrt(364)),
        (1, 1 / math.sqrt(5), 1 / math.sqrt(6)),
    ]:
        for layout in ("pre", "post"):
            got = fn((1, 3), (0, -2), layout, eps)
            want = (0, 1 / math.sqrt(1 + eps)) if layout == "pre" else (raw, final)
            for name, value, target in zip(("block four", "last norm"), got, want, strict=True):
                assert math.isclose(value, target, abs_tol=1e-10), (
                    f"{layout} at {name}, epsilon={eps}: got {value}, expected {target}. "
                    "Check centering and the number of normalizations."
                )
    for layout in ("pre", "post"):
        a, b = fn((3, 3, 3), (-1, 0, 1), layout, 1 / 3)
        assert math.isclose(a, -1) and math.isclose(b, -1), "Keep the sign and use every feature."
    print("All tests in test_changes passed!")


def compare(eps):
    x = (0,) * 4 + (2,) * 4
    directions = {"shift": (1,) * 8, "contrast": (1, -1) * 4, "radial": (-1,) * 4 + (1,) * 4}
    print(f"\nepsilon = {eps:g}. Feature 1 starts at {x[0]}.")
    print("Very small changes can round to zero. Compare both epsilon settings.")
    print("patch        layout   input change   after block 4   after final norm")
    for name, direction in directions.items():
        patch = [s / 8 for s in direction]
        for layout in ("pre", "post"):
            before, after = changes(x, patch, layout, eps)
            print(f"{name:<12} {layout:<6} {patch[0]:13.6f} {before:15.9f} {after:18.9f}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_changes(changes)
    compare(1e-5)
    # Try it yourself. How does epsilon affect the three directions?
    compare(0.25)
