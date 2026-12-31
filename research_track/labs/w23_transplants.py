"""W23 · Which rescues survive a longer transplant?

Predict how many pairs could succeed under both schedules. Then ask which
image site should receive the donor's message if the two layouts disagree.

The counts come from Images Talk Back, v3, Appendix F.1, Table 30, text→image,
successful donor to failed recipient, λ=1 (https://arxiv.org/html/2610.13941v3).
The half-gap goal and two-site attention example are our own. CPU and NumPy only.
"""

import numpy as np


def tables(n: int, early: int, full: int) -> list[tuple[int, int, int, int]]:
    """List (both, early only, full only, neither) in increasing overlap order."""
    if n < 1 or not (0 <= early <= n and 0 <= full <= n):
        raise ValueError("Use a positive panel size and counts from zero through n.")
    return [
        (both, early - both, full - both, n - early - full + both)
        for both in range(max(0, early + full - n), min(early, full) + 1)
    ]


def message(q, image_keys, text_keys, text_values) -> np.ndarray:
    """One scalar head, with one query per image site. All inputs are vectors.

    As in Eq. 16, image keys participate in the joint softmax even when
    measuring just the text contribution. A scalar head has scale one.
    """
    scores = np.outer(q, np.concatenate([image_keys, text_keys]))
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights[:, len(image_keys) :] @ text_values


def main() -> None:
    n, early, full = 400, 151, 74
    rows = tables(n, early, full)
    print("Table 30 · final rescues on the same pairs")
    print(f"Steps 1–8   {early}/{n} ({early / n:.2%})    Steps 1–40   {full}/{n} ({full / n:.2%})")
    print("Two possible pairings      both   early only   full only   neither")
    for label, row in [("Least overlap", rows[0]), ("Most overlap", rows[-1])]:
        print(f"{label:<24}{row[0]:7}{row[1]:13}{row[2]:12}{row[3]:10}")
    lost = rows[-1][1]
    print(f"Lost {lost}–{rows[0][1]} early rescues, at least {lost}/{early} (≈{lost / early:.2%}).")
    print(f"Net loss {early - full}. Exact switch rates require the paired outcomes.")

    # A proposed net rescue target on this panel, independent of which IDs switch.
    target = full + (early - full + 1) // 2
    print(f"Proposed half-gap goal   {target}/{n} ({target / n:.2%}), {target - full} net gains.")

    # Zero image values. Two text tokens supply opposite signs.
    print("\nSynthetic sites · desired signs (+, −). Which queries place the text correctly?")
    print("Query order           cached donor B     recipient Q with donor text K,V")
    q = np.log(3) * np.array([1.0, -1.0])
    image_keys = np.zeros(2)
    text = np.array([1.0, -1.0])
    for label, donor, recipient in [
        ("Aligned", q, q),
        ("Donor reversed", -q, q),
        ("Recipient reversed", q, -q),
    ]:
        direct = message(donor, image_keys, text, text)
        recomputed = message(recipient, image_keys, text, text)
        print(f"{label:<22}{direct!s:<19}{recomputed}")
    print("Spatial mismatch is a hypothesis. This toy leaves the cause of the gap open.")


if __name__ == "__main__":
    main()
