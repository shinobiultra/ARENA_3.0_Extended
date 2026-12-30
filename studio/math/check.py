"""Recompute one whiteboard example offline. Run python3 check.py W03 (or all)."""

import argparse
from fractions import Fraction as Q
from itertools import product
from math import log2, sqrt


def check(got, expected):
    if got != expected:
        raise AssertionError(f"Expected {expected}, computed {got}")


def w03():
    """Forward pass on the four values from the W03 math case."""
    values = [(1, 1), (2, 1), (1, 2), (2, 2)]

    def logits(weights, rows):
        x, y = (
            sum(w * v[i] for w, v in zip(weights, rows, strict=True)) for i in (0, 1)
        )
        return x + 2 * y, -x + y

    def gap(weights, rows):
        a, b = logits(weights, rows)
        return a - b

    # Enumerate positive mixtures on a 1/32 grid. The open bounds follow by hand.
    hits = []
    for a, b, c in product(range(1, 30), repeat=3):
        d = 32 - a - b - c
        if d <= 0 or logits((a, b, c, d), values) != (124, -4):
            continue
        p = [Q(i, 32) for i in (a, b, c, d)]
        t = p[0]
        hits.append(t)
        baseline = gap(p, values)
        zero = gap(p, [(0, 0), *values[1:]]) - baseline
        reduced = [w / sum(p[1:]) for w in p[1:]]
        mask = gap(reduced, values[1:]) - baseline
        check((baseline, zero, mask), (4, -3 * t, t / (1 - t)))
        check(gap(p, [values[0]] * 4), gap(reduced, [values[0]] * 3))
        if t == Q(1, 2):
            check((zero, mask), (Q(-3, 2), 1))
            print(
                f"W03  At t={t}, baseline {baseline}, zeroing {zero}, masking +{mask}"
            )
    check(hits, [Q(i, 32) for i in range(13, 20)])


def w22():
    """Recover partials from function values and integrate them exactly."""

    def compare(k):
        def margin(x, y):
            return 4 * x + 5 * y + k * x * (1 - x) * y * (1 - y) * (x - y)

        def derivative(fn, t):
            # Exact for the cubic in either input. Stay within the unit square at both endpoints.
            if t == 0 or t == 1:
                h = Q(1, 4) if t == 0 else Q(-1, 4)
                return sum(
                    a * fn(t + i * h) for i, a in enumerate((-11, 18, -9, 2))
                ) / (6 * h)
            h = Q(1, 8)
            return (fn(t - 2 * h) - 8 * fn(t - h) + 8 * fn(t + h) - fn(t + 2 * h)) / (
                12 * h
            )

        def gradient(x, y):
            return derivative(lambda s: margin(s, y), x), derivative(
                lambda s: margin(x, s), y
            )

        for x, y in product((0, 1), repeat=2):
            check(margin(x, y), 4 * x + 5 * y)
            check(gradient(x, y), (4, 5))

        # Boole's rule integrates degree-four partials along the diagonal.
        cx = cy = Q(0)
        for i, weight in enumerate((7, 32, 12, 32, 7)):
            t = Q(i, 4)
            check(margin(t, t), 9 * t)
            dx, dy = gradient(t, t)
            cx += Q(weight, 90) * dx
            cy += Q(weight, 90) * dy
        check((cx, cy), (4, 5) if k == 0 else (5, 4))
        extra = margin(Q(1, 2), Q(1, 4)) - Q(13, 4)
        check(extra, 0 if k == 0 else Q(45, 128))
        print(f"W22  k={k}, credits ({cx}, {cy}), excess at (1/2, 1/4) {extra}")

    for k in (0, 30):
        compare(k)


def w23():
    """Check the optimum and the norm budget by projection and enumeration."""
    target = (1, 0, 0)

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v, strict=True))

    # Project target onto the plane where the protected score stays fixed.
    for epsilon in (Q(1), Q(1, 10), Q(1, 1000)):
        protected = (1, epsilon, 0)
        scale = dot(target, protected) / dot(protected, protected)
        projected = [a - scale * b for a, b in zip(target, protected, strict=True)]
        shortest = [v / dot(target, projected) for v in projected]
        check(shortest, [1, -1 / epsilon, 0])
        check(
            (dot(protected, shortest), dot(shortest, shortest)), (0, 1 + 1 / epsilon**2)
        )
    # Grid includes the exact minimizer. The inequality in the answer covers all real edits.
    protected = (1, Q(1, 10), 0)
    feasible = [(1, Q(i, 10), Q(j, 10)) for i, j in product(range(-20, 21), repeat=2)]
    best = min((abs(dot(protected, v)), v) for v in feasible if dot(v, v) <= 5)
    check(best, (Q(4, 5), (1, -2, 0)))
    check(dot((0, 1, 0), target), 0)
    print(
        f"W23  Shortest length {sqrt(101):.4f}, least spillover within budget {best[0]}"
    )


def w29():
    """Average over all possible replacement donors for each query."""
    rows = []
    # Each tuple is (question's preferred sign, truth, donor). +1 means red.
    for q, counts in ((1, [9, 3, 3, 1]), (-1, [1, 3, 3, 9])):
        for (y, d), count in zip(product((1, -1), repeat=2), counts, strict=True):
            rows.extend([(q, y, d)] * count)
    check(len(rows), 32)

    def correct(q, y, d):
        prior = Q(3, 10) if q == 1 else Q(-1, 5)
        return (prior + 2 * d) * y > 0

    def replacement(same_question):
        outcomes = [
            correct(q, y, other_d)
            for q, y, _ in rows
            for other_q, _, other_d in rows
            if not same_question or other_q == q
        ]
        return Q(sum(outcomes), len(outcomes))

    paired = Q(sum(correct(*row) for row in rows), len(rows))
    absent = Q(sum(correct(q, y, 0) for q, y, _ in rows), len(rows))
    global_swap, matched = replacement(False), replacement(True)
    check((paired, global_swap, matched, absent), (Q(5, 8), Q(1, 2), Q(5, 8), Q(3, 4)))
    bits = 0.0
    for q, y, d in rows:
        n_q = sum(a == q for a, _, _ in rows)
        n_qy = sum((a, b) == (q, y) for a, b, _ in rows)
        n_qd = sum((a, c) == (q, d) for a, _, c in rows)
        bits += log2(Q(rows.count((q, y, d)) * n_q, n_qy * n_qd)) / len(rows)
    check(bits, 0)
    print(
        f"W29  Paired {paired}, global {global_swap}, within question {matched}, absent {absent}, {bits:g} bits"
    )


if __name__ == "__main__":
    cases = {"W03": w03, "W22": w22, "W23": w23, "W29": w29}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=[*cases, "all"], type=lambda s: s if s == "all" else s.upper()
    )
    choice = parser.parse_args().case
    for week, run in cases.items():
        if choice in (week, "all"):
            run()
