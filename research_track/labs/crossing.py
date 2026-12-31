"""How much agreement can selecting boundary crossings create? Standard library only.

Uses the profile statistic in Stevinson et al. §5.1 on an invented linear example.
https://arxiv.org/html/2510.11709v2#S5.SS1
"""

import argparse
from math import cos, pi, sin, sqrt
from statistics import correlation, fmean

CLEAN = (0.5, -0.5)
# Source, target, then four classes that cannot win within one unit of CLEAN.
WEIGHTS = ((1, 0), (0, 1), (1, 0), (-1, 0), (0, 1), (0, -1))
BIASES = (0, 0, -3, -3, -3, -3)


def logits(x, y):
    """The representation is the input itself. Each weight is also a logit gradient."""
    return tuple(u * x + v * y + b for (u, v), b in zip(WEIGHTS, BIASES, strict=True))


def crosses(dx, dy):
    """Did the target win? The smaller class index wins ties."""
    scores = logits(CLEAN[0] + dx, CLEAN[1] + dy)
    return max(range(len(scores)), key=scores.__getitem__) == 1


def profiles(dx, dy):
    """Return input and latent profiles on the four other classes, in label order."""
    sx, sy = WEIGHTS[0]
    tx, ty = WEIGHTS[1]
    observed = tuple(u * dx + v * dy for u, v in WEIGHTS[2:])
    predicted = tuple(u * (tx - sx) + v * (ty - sy) for u, v in WEIGHTS[2:])
    return observed, predicted


def summarize(n=16384):
    """Approximate averages under uniform angle by a midpoint grid, avoiding boundary ties."""
    if not isinstance(n, int) or n <= 0 or n % 4:
        raise ValueError("Use a positive multiple of four.")
    crossed, remaining, control = [], [], []
    for i in range(n):
        angle = 2 * pi * (i + 0.5) / n
        dx, dy = cos(angle), sin(angle)
        a, r = profiles(dx, dy)
        rho = correlation(a, r)  # Keep the same source and target even for the baseline.
        if crosses(dx, dy):
            crossed.append(rho)
            # Deliberately misassign the first two predictions. Keep the observations fixed.
            control.append(correlation(a, (r[1], r[0], r[2], r[3])))
        else:
            remaining.append(rho)
    return {
        "n": n,
        "crossings": len(crossed),
        "all": fmean(crossed + remaining),
        "crossed": fmean(crossed),
        "remaining": fmean(remaining),
        "control": fmean(control),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("forecast", "reveal"), nargs="?", default="forecast")
    args = parser.parse_args()
    print("Scores are x, y, x−3, −x−3, y−3, −y−3. Start at (½, −½) and move one unit.")
    print("Choose the angle uniformly. The first class wins ties with the second.")
    print("For the other four scores, compare the changes caused by your move with")
    print("the changes a step of (target weight − source weight) would give.")
    print("Predict the fraction won by the second class and the mean Pearson correlation")
    print("on those moves. What if you exchange just the first two predicted entries?")
    if args.phase == "forecast":
        print("Run with 'reveal' to compare.")
        return

    result = summarize()
    print(f"Midpoint grid · {result['crossings']}/{result['n']} crossings")
    for group in ("all", "crossed", "remaining", "control"):
        print(f"{group:10}  {result[group]: .6f}")
    print("The control uses the same crossings. Each row averages one Pearson r per move.")
    print(f"Exact mean on crossings · 2√2/π ≈ {2 * sqrt(2) / pi:.6f}")


if __name__ == "__main__":
    main()
