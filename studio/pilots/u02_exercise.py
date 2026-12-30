"""Will the largest image fit? Count matrix multiply-accumulates (MACs).

Predict the effect of merging, implement costs and run python u02_exercise.py.
Use Python 3.10+ and the standard library.
"""


def costs(side, merge, patch=16, width=32, text=64):
    """Return (tokens, block MACs, patch projection MACs) for one square RGB image.

    The image tiles exactly into square patches. Project each RGB patch to width d.
    If merge is True, average every 2 by 2 group of projected patches. Append the
    text tokens. Count Q, K, V, output, both d -> 4d -> d maps, scores and weighted
    values. Ignore the averages, softmax and all other non-matrix operations.
    """
    raise NotImplementedError("Implement costs, then run this file again.")


def test_costs(fn):
    # A 4 by 4 image with 2 by 2 patches. Each dot product of length d costs d MACs.
    for merge, width, text, want in [
        (False, 2, 0, (4, 256, 96)),
        (True, 2, 0, (1, 52, 96)),
        (True, 3, 1, (2, 240, 144)),
        (False, 3, 1, (5, 690, 144)),
    ]:
        got = fn(4, merge, 2, width, text)
        assert len(got) == 3, "Return the length and two separate costs."
        for name, x, y in zip(("tokens", "block", "patches"), got, want, strict=True):
            assert x == y, (
                f"{name}, merge={merge}, width={width}, text={text}: got {x}, expected {y}."
            )
    for merge, want in [(False, (18, 65664, 6912)), (True, (6, 19584, 6912))]:
        got = fn(12, merge, 3, 16, 2)
        assert tuple(got) == want, (
            f"Try 3 by 3 patches with 2 text tokens. Got {got}, expected {want}."
        )
    print("All tests in test_costs passed!")


def compare(budget):
    print(f"\nTokens, block, patches and total are per image. Batch limit at {budget:,} MACs.")
    print(
        " side  merge  tokens      block     patches        total       batch   images@10880    block@10880"
    )
    for side in (128, 256, 512):
        for merge in (False, True):
            n, block, patches = costs(side, merge)
            total = block + patches
            images, rest = divmod(10_880, n)
            assert not rest, "Check the number of tokens after merging."
            size = int(budget // total) or "infeasible"
            print(
                f"{side:5} {merge!s:>6} {n:7} {block:10,} {patches:11,} {total:12,}"
                f" {size:>11} {images:14} {images * block:14,}"
            )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the exercise tests can check your answer.")
    test_costs(costs)
    compare(40_000_000)
    # Try it yourself. Which rows cross a batch boundary at your new budget?
    compare(30_000_000)
