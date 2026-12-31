"""Separate a weak training direction from a narrow validation panel.

    python u06.py --check
    python u06.py --weak 1 --ridge 4
    python u06.py --all

Standard library. The columns of X are scaled coordinate directions in
64-dimensional observation space. This makes the singular values and
minimum-norm solution explicit. We deliberately engineer a weak direction.
"""
import argparse
import math
import random
from statistics import mean, median

N = 64
WIDTHS = (16, 32, 56, 63, 64, 65, 72, 96, 128)
CUTOFF = 1e-12  # relative to the largest singular value


def design(weak):
    # The first column holds the signal, coefficient +1. Column 64 is weak.
    # Column 65 points along the same axis. Further columns repeat earlier axes.
    return ([(j, 8.0) for j in range(63)] + [(63, weak)]
            + [(j, 8.0) for j in reversed(range(64))])


def fit(columns, noise, ridge=0.0):
    # Disjoint row supports make X X^T diagonal. Its diagonal d is the
    # squared row norm. Each fitted row's minimum-norm weights are parallel
    # to that row. Ridge minimizes sum of squared residuals + ridge * ||b||^2.
    d = [0.0] * N
    for j, scale in columns:
        d[j] += scale**2
    keep = [v > max(d) * CUTOFF**2 for v in d]
    eig = [v for j, v in enumerate(d) if keep[j]]
    y = list(noise)
    y[0] += 8
    coef = [a * y[j] / (d[j] + ridge) if keep[j] else 0 for j, a in columns]
    predicted = [0.0] * N
    for b, (j, scale) in zip(coef, columns):
        predicted[j] += b * scale
    train = sum((x - z)**2 for x, z in zip(y, predicted)) / N
    delta = coef.copy()
    delta[0] -= 1
    # Independent random signs give E[xx^T] = I. Risk is against clean labels.
    risk = sum(v**2 for v in delta)
    # A restricted panel only varies the first four test coordinates.
    narrow = sum(v**2 for v in delta[:4])
    # Unit-variance independent training noise. This excludes squared bias.
    variance = sum(v / (v + ridge)**2 for v in eig)
    return dict(train=train, risk=risk, narrow=narrow, delta=delta,
                variance=variance, rank=len(eig), smallest=math.sqrt(min(eig)),
                condition=math.sqrt(max(eig) / min(eig)))


def mse(panel, error):
    return mean(sum(x * b for x, b in zip(row, error))**2 for row in panel)


def example(weak, ridge):
    print("Fixed example. Only training response 64 has a +1 error.")
    print(" p  rank  min_sv  cond     train MSE   full risk   narrow   clean   ridge risk")
    noise = [0] * 63 + [1]
    for p in (63, 64, 65):
        x = design(weak)[:p]
        row = fit(x, noise)
        clean = fit(x, [0] * N)["risk"]
        reg = fit(x, noise, ridge)["risk"]
        print(f"{p:2}  {row['rank']:4}  {row['smallest']:6.3f} {row['condition']:6.2f}"
              f"   {row['train']:10.6f} {row['risk']:11.6f} {row['narrow']:8.4f}"
              f" {clean:7.4f}  {reg:11.6f}")


def panel_control():
    """Three fixed predictors with the same error magnitude on different axes."""
    all_axes = [[8 * (i == j) for j in range(64)] for i in range(64)]
    narrow = [[2 * (i == j) for j in range(64)] for i in range(4)]
    errors = [[int(j == axis) for j in range(64)] for axis in (4, 0, 5)]
    broad = [mse(all_axes, e) for e in errors]
    partial = [mse(narrow, e) for e in errors]
    assert broad == [1, 1, 1] and partial == [0, 1, 0]
    print("\nPanel control. Three separate predictors err by one on axes 5, 1 and 6.")
    print("All axes:", broad, "  First four only:", partial)


def sweep(ridge, verbose):
    print("\n30 nested designs. Weak scale each time from 1/8, 1/4, 1/2, 1, 2.")
    print("Unit Gaussian training noise. The 64 independent test rows are fresh random signs.")
    print("Full risk over seeds                         Median diagnostics")
    print(" p       min   median     mean      max   rank  train MSE   cond   test   ridge   clean")
    logs = {p: [] for p in WIDTHS}
    for seed in range(30):
        rng = random.Random(seed)
        weak = 2.0**rng.randint(-3, 1)
        x = design(weak)
        noise = [rng.gauss(0, 1) for _ in range(N)]
        held = random.Random(10000 + seed)
        panel = [[held.choice((-1, 1)) for _ in x] for _ in range(64)]
        for p in WIDTHS:
            row = fit(x[:p], noise)
            row.update(seed=seed, weak=weak, test=mse(panel, row["delta"]),
                       ridge=fit(x[:p], noise, ridge)["risk"],
                       clean=fit(x[:p], [0] * N)["risk"])
            logs[p].append(row)
            if verbose:
                print(seed, p, {k: v for k, v in row.items() if k != "delta"})
    for p, rows in logs.items():
        risks = [row["risk"] for row in rows]
        fields = ("rank", "train", "condition", "test", "ridge", "clean")
        stats = [median(row[key] for row in rows) for key in fields]
        print(f"{p:3} {min(risks):8.3f} {median(risks):8.3f} {mean(risks):8.3f}"
              f" {max(risks):8.3f} {stats[0]:6.0f} {stats[1]:10.4f} {stats[2]:6.1f}"
              f" {stats[3]:6.2f} {stats[4]:7.3f} {stats[5]:7.3f}")
    print("Every seed is retained. The final extra column shares the signal axis,")
    print("so minimum norm splits its coefficient and incurs bias even without noise.")
    print("When s is small the variance term 1/s^2 can dominate a sample mean.")
    return logs


def check(logs):
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    x = design(0.25)
    noise = [0] * 63 + [1]
    rows = [fit(x[:p], noise) for p in (63, 64, 65)]
    for row, rank, train, risk in zip(rows, (63, 64, 64), (1/64, 0, 0), (0, 16, 16/1025)):
        assert row["rank"] == rank and row["narrow"] == 0
        assert abs(row["train"] - train) < 1e-14
        assert abs(row["risk"] - risk) < 1e-14
    assert math.isclose(fit(x[:64], noise, 1)["risk"], 16/289 + 1/4225)
    assert rows[1]["condition"] == 32
    # Explicit orthogonal basis probes independently verify population risk.
    for p in (63, 64, 65, 128):
        r = fit(x[:p], noise)
        basis = [[math.sqrt(p) * (i == j) for j in range(p)] for i in range(p)]
        assert math.isclose(mse(basis, r["delta"]), r["risk"], abs_tol=1e-12)
        # Sum the effects of orthogonal response errors to check the variance.
        base = fit(x[:p], [0] * N)["delta"]
        total = 0.0
        for i in range(N):
            changed = fit(x[:p], [int(i == j) for j in range(N)])
            total += sum((a - b)**2 for a, b in zip(changed["delta"], base))
        assert math.isclose(total, r["variance"])
    assert all(len(rows) == 30 for rows in logs.values())
    for p, rows in logs.items():
        assert all(r["rank"] == min(p, N) for r in rows)
        assert all(r["clean"] == (0.5 if p == 128 else 0) for r in rows)
        if p >= N:
            assert max(r["train"] for r in rows) < 1e-20
    print("Checks passed for 270 nested fits, exact basis risks and variance diagnostics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak", type=float, default=0.25, help="fixed example only")
    parser.add_argument("--ridge", type=float, default=1.0, help="ridge penalty on squared norm")
    parser.add_argument("--all", action="store_true", help="print every seed and width")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not (1e-4 <= args.weak <= 8 and 0 <= args.ridge <= 1000):
        parser.error("Use a weak scale in [0.0001, 8] and a ridge penalty in [0, 1000].")
    print(f"Relative singular cutoff {CUTOFF:g}. Ridge comparison uses penalty {args.ridge:g}.")
    example(args.weak, args.ridge)
    panel_control()
    logs = sweep(args.ridge, args.all)
    if args.check:
        check(logs)


if __name__ == "__main__":
    main()
