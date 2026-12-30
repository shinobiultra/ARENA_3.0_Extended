"""Can perfect predictions hide a lookup table? Standard library, no downloads.

    python u05.py --check
    python u05.py --scale 2
    python u05.py --seed 41 --penalty 8

A scene has a scalar cue x and an optional one-hot identity multiplied by s.
There are 64 training and 64 fresh identities. A width k gives one coordinate
to each of the first k IDs in each group. This costs 1 + 2k parameters.
A new view changes only cue magnitude. An ID swap keeps the entire cue fixed.
"""
import argparse
import math
import random

N = 64
WIDTHS = (0, 16, 32, 48, 64)
CUES = tuple(1 if i % 2 == 0 else -1 for i in range(2 * N))


def random_labels(seed):
    """Draw labels once per identity. Balance each block of 16 by cue sign."""
    rng = random.Random(seed)
    labels = [0] * (2 * N)
    for start in range(0, 2 * N, 16):
        for parity in (0, 1):
            values = [-1, 1] * 4
            rng.shuffle(values)
            labels[start + parity : start + 16 : 2] = values
    return labels


def fit(labels, k, s, lam, omit=None):
    """Exactly minimize sum of squared residuals + lam * squared weight norm.

    For fixed cue weight w, the best coded weight is
    b_i = s * (y_i - w*x_i) / (s*s + lam).
    Substituting it leaves a weighted regression on the cue alone. There is
    no intercept or iterative optimizer. Every unused ID has unique optimum 0.
    """
    train = [i for i in range(N) if i != omit]
    a = [lam / (s * s + lam) if i < k else 1.0 for i in train]
    w = math.fsum(t * labels[i] * CUES[i] for i, t in zip(train, a))
    w /= lam + math.fsum(a)  # every training cue has squared value 1
    b = [0.0] * (2 * k)
    for i in train:
        if i < k:
            b[i] = s * (labels[i] - w * CUES[i]) / (s * s + lam)

    def score(scene, cue):
        group, index = divmod(scene, N)
        extra = s * b[group * k + index] if index < k else 0
        return w * cue + extra

    # Check the normal equations independently for the cue and every ID.
    residual = {i: labels[i] - score(i, CUES[i]) for i in train}
    assert math.isclose(math.fsum(CUES[i] * r for i, r in residual.items()),
                        lam * w, abs_tol=1e-10)
    for j in range(k):
        assert math.isclose(s * residual.get(j, 0), lam * b[j], abs_tol=1e-10)
        assert b[k + j] == 0
    return score, w


def count(labels, k, s, lam):
    score, w = fit(labels, k, s, lam)
    def correct(i, source, magnitude):
        prediction = 1 if score(source, magnitude * CUES[i]) >= 0 else -1
        return int(prediction == labels[i])

    # The donor is the other member of the pair 0/1, 2/3, etc.
    # It had the opposite training cue. Its label never enters scoring.
    view = [0.5 if i % 4 < 2 else 1.5 for i in range(N)]
    train = sum(correct(i, i, 1) for i in range(N))
    seen = sum(correct(i, i, view[i]) for i in range(N))
    fresh = sum(correct(i + N, i + N, view[i]) for i in range(N))
    swap = sum(correct(i, i ^ 1, view[i]) for i in range(N))
    return train, seen, fresh, swap, w


def check():
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    for k in WIDTHS:
        tr, seen, fresh, swap, _ = count(CUES, k, 16, 16)
        assert (tr, seen, fresh) == (64, 64, 64)
        assert swap == {0: 64, 16: 64, 32: 64, 48: 40, 64: 0}[k]
        for seed in range(30):
            tr, seen, fresh, _, w = count(random_labels(seed), k, 16, 16)
            assert w == 0 and tr == seen == 32 + k // 2 and fresh == 32
    model, w = fit(CUES, 64, 16, 16)
    assert math.isclose(w, 4 / 21)
    assert math.isclose(model(0, 0.5), 6 / 7)
    assert math.isclose(model(1, 0.5), -2 / 3)
    omitted, weight = fit(CUES, 64, 16, 16, omit=0)
    assert math.isclose(omitted(0, 0.5), weight / 2)
    assert math.isclose(weight, 63 / 335)
    assert count(CUES, 64, 2, 16)[3] == 64
    print("Checks passed for 5 widths, 30 random label sets, the omitted ID and a smaller ID scale.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=16)
    parser.add_argument("--penalty", type=float, default=16)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    s, lam = args.scale, args.penalty
    if not (0 <= s <= 1000 and 0.001 <= lam <= 1000):
        parser.error("Use a scale from 0 to 1000 and a penalty from 0.001 to 1000.")
    if args.check:
        check()
    print(f"ID scale {s:g}, ridge penalty {lam:g}. Correct out of 64. A zero score predicts +1.")
    for title, labels in (("Cue labels", CUES), ("Random labels", random_labels(args.seed))):
        print(f"\n{title}       k   weights   train   seen   fresh   swapped   cue weight")
        for k in WIDTHS:
            tr, seen, fresh, swap, w = count(labels, k, s, lam)
            print(f"{'':17}{k:3}{1 + 2 * k:9}{tr:8}{seen:7}{fresh:8}{swap:10}{w:13.6f}")
    print("\nScene 0, cue +0.5, all ID slots. Keep the cue fixed and exchange only the ID.")
    for omit in (None, 0):
        score, w = fit(CUES, N, s, lam, omit)
        group = "All scenes" if omit is None else "Omit scene 0"
        print(f"{group:13} cue {w/2:+.6f}  own {score(0, 0.5):+.6f}  donor {score(1, 0.5):+.6f}")


if __name__ == "__main__":
    main()
