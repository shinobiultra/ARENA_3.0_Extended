"""Which switch survived? Optional W17 exercise. Python 3.10+ standard library.

Run without arguments for the exercise. After predicting, try --show or --check.
Examples
    python spectra.py --show --d 0.01 --h 0
    python spectra.py --show --d 0 --h 0 --tie 45
    python spectra.py --show --d 0.006 --h -0.008
    python spectra.py --check

All probabilities are specified. The sums enumerate the full constructed law.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from itertools import product

TOL = 1e-12
FIT = 0.75
SHIFT = 0.25
SIGNS = (-1, 1)


@dataclass(frozen=True)
class Axis:
    """One unit direction in the (tag, switch) plane, after keeping brightness."""

    c: float
    s: float

    def code(self, tag: int, switch: int) -> float:
        return self.c * tag + self.s * switch

    def fit_variance(self, d: float, h: float) -> float:
        return (1 + d) * self.c**2 + (1 - d) * self.s**2 + 2 * h * self.c * self.s


def principal(d: float, h: float, tie: float = 0.0) -> Axis:
    """Solve the 2x2 covariance block analytically. Tie angle is in degrees."""
    if not all(math.isfinite(x) for x in (d, h, tie)) or math.hypot(d, h) >= 1:
        raise ValueError("Choose finite parameters with d² + h² < 1.")
    theta = math.radians(tie) if d == h == 0 else math.atan2(h, d) / 2
    return Axis(math.cos(theta), math.sin(theta))


def support(q: float):
    """Eight rows (probability, brightness, tag, switch)."""
    if not 0 < q < 1:
        raise ValueError("The tag must sometimes agree and sometimes disagree.")
    for sign, tag, y in product(SIGNS, repeat=3):
        yield (q if tag == y else 1 - q) / 4, 10 * sign, tag, y


def refit(axis: Axis) -> float:
    """Population least squares at q=3/4. The independent brightness has slope zero."""
    rows = [(p, axis.code(tag, y), y) for p, _, tag, y in support(FIT)]
    return math.fsum(p * t * y for p, t, y in rows) / math.fsum(p * t * t for p, t, _ in rows)


def credit(score: float, y: int) -> float:
    """A tie earns half a correct decision. Treat roundoff around zero as a tie."""
    return 0.5 if abs(score) <= TOL else float(score * y > 0)


@dataclass(frozen=True)
class Result:
    accuracy: float
    risk: float
    response: float


def evaluate(axis: Axis, slope: float, q: float) -> Result:
    """Use one frozen slope for both distributions and the paired switch intervention."""

    def score(tag: int, y: int) -> float:
        return slope * axis.code(tag, y)

    accuracy = math.fsum(p * credit(score(tag, y), y) for p, _, tag, y in support(q))
    risk = math.fsum(p * (score(tag, y) - y) ** 2 for p, _, tag, y in support(q))
    effects = [(score(b, 1) - score(b, -1)) / 2 for b in SIGNS]
    return Result(accuracy, risk, sum(effects) / len(effects))


def show(d: float, h: float, tie: float) -> None:
    axis = principal(d, h, tie)
    radius = math.hypot(d, h)
    kept = 100 + axis.fit_variance(d, h)
    print(f"Fit eigenvalues 100, {1 + radius:.6f}, {1 - radius:.6f}    cutoff gap {2 * radius:.6f}")
    print(
        f"Kept direction (b,y) = ({axis.c:.6f}, {axis.s:.6f})    fit variance kept {kept / 102:.6%}"
    )
    if not radius:
        print(f"Exact tie. This is one optimal axis, selected at {tie:g} degrees.")
    print("Rows with brightness +10 (probabilities refer to all eight rows)")
    print(" b   y    probability at q=.75     code       frozen score")
    for p, x, b, y in support(FIT):
        if x > 0:
            t = axis.code(b, y)
            print(f"{b:+2}  {y:+2}           {p:8.4f}        {t:9.5f}     {axis.s * t:9.5f}")
    print("Reader                 beta    Acc(.75) Acc(.25) MSE(.75) MSE(.25) Response")
    for name, direction, slope in [
        ("Frozen", axis, axis.s),
        ("Refit at .75", axis, refit(axis)),
        ("Keep y instead", Axis(0, 1), 1.0),
    ]:
        base, shifted = [evaluate(direction, slope, q) for q in (FIT, SHIFT)]
        print(
            f"{name:<19} {slope:8.4f}  {base.accuracy:7.2%}  {shifted.accuracy:7.2%} "
            f"{base.risk:8.4f} {shifted.risk:8.4f}  {base.response:7.4f}"
        )
    print("Raw y and exact residual restoration both give the uncompressed score y.")


def check() -> None:
    """Compare direct finite sums to covariance identities and hand-worked edge cases."""

    def close(actual: float, expected: float) -> None:
        if not math.isclose(actual, expected, abs_tol=TOL, rel_tol=TOL):
            raise AssertionError((actual, expected))

    for q in (FIT, SHIFT):
        close(sum(p for p, *_ in support(q)), 1.0)
    for d, h, angle in [
        (0.01, 0, 0),
        (-0.01, 0, 0),
        (0, 0, 0),
        (0, 0, 45),
        (0, 0, 90),
        (0.006, -0.008, 0),
        (0.002, 0.003, 0),
        (0.007, -0.001, 0),
    ]:
        u = principal(d, h, angle)
        c, s = u.c, u.s
        close(c * c + s * s, 1)
        close(u.fit_variance(d, h), 1 + math.hypot(d, h))
        close((1 + d) * c + h * s, (1 + math.hypot(d, h)) * c)
        close((1 - d) * s + h * c, (1 + math.hypot(d, h)) * s)
        close(refit(u), (s + 0.5 * c) / (1 + c * s))
        for q in (FIT, SHIFT):
            for beta in (s, refit(u)):
                r = evaluate(u, beta, q)
                rho = 2 * q - 1
                close(r.response, beta * s)
                close(r.risk, 1 - 2 * beta * (s + rho * c) + beta**2 * (1 + 2 * rho * c * s))
                # Changing the sign of a basis vector must leave predictions unchanged.
                reverse = evaluate(Axis(-c, -s), -beta, q)
                close(r.accuracy, reverse.accuracy)
                close(r.risk, reverse.risk)
                close(r.response, reverse.response)
    x = principal(0.01, 0)
    close(evaluate(x, x.s, FIT).accuracy, 0.5)
    close(evaluate(x, refit(x), FIT).accuracy, 0.75)
    close(evaluate(x, refit(x), SHIFT).accuracy, 0.25)
    close(evaluate(x, refit(x), SHIFT).risk, 1.75)
    y = principal(-0.01, 0)
    close(evaluate(y, y.s, SHIFT).risk, 0)
    t = principal(0.006, -0.008)
    close(refit(t), 0)
    close(evaluate(t, t.s, FIT).response, 0.2)
    close(evaluate(t, refit(t), FIT).accuracy, 0.5)
    for _, _, b, label in support(FIT):
        code = t.code(b, label)
        close(2 * math.copysign(1, code) - math.sqrt(5) * code, label)
    print("Passed covariance, support, risk, response, sign, tie and transfer checks.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--d", type=float, default=0.01, help="half the variance difference")
    parser.add_argument("--h", type=float, default=0.0, help="off-diagonal covariance")
    parser.add_argument("--tie", type=float, default=0.0, help="angle at d=h=0, in degrees")
    parser.add_argument("--show", action="store_true", help="reveal the selected calculation")
    parser.add_argument("--check", action="store_true", help="test the worked calculations")
    opts = parser.parse_args()
    if opts.check:
        check()
    if opts.show:
        try:
            show(opts.d, opts.h, opts.tie)
        except ValueError as exc:
            parser.error(str(exc))
    elif not opts.check:
        print(
            "First try spectra.html. Predict the frozen switch response and the shifted probe accuracy."
        )
        print(
            "Then run python spectra.py --show to compare your answers, or --help for more options."
        )


if __name__ == "__main__":
    main()
