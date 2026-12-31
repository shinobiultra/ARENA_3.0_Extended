"""Atlas u04. What survives a residual block?

Python 3.10+ and the standard library.
    python3 u04.py --check
    python3 u04.py --epsilon 0.25 --branch 0.1

The two placements follow Xiong et al., Figure 1.
https://arxiv.org/pdf/2002.04745#page=2
The four-block example and the weak branch below are local teaching choices.
"""

import argparse
import math

X = (0.0,) * 4 + (2.0,) * 4
SHIFT = (1.0,) * 8
RADIAL = (-1.0,) * 4 + (1.0,) * 4
TANGENT = (1.0, -1.0) * 4
DIRECTIONS = {"shift": SHIFT, "radial": RADIAL, "tangent": TANGENT}
DELTA = 1 / 8


def mean(x):
    return math.fsum(x) / len(x)


def norm(x):
    return math.sqrt(math.fsum(a * a for a in x))


def add(x, direction, scale=1.0):
    return tuple(a + scale * b for a, b in zip(x, direction, strict=True))


def ln(x, eps):
    """LayerNorm across eight features, population variance and no learned affine."""
    mu = mean(x)
    centered = [a - mu for a in x]
    scale = math.sqrt(mean([a * a for a in centered]) + eps)
    return tuple(a / scale for a in centered)


def branch(x, strength):
    """A fixed, bounded nonlinear response with alternating signs."""
    return tuple(strength * sign * math.tanh(v) for sign, v in zip(TANGENT, x, strict=True))


def capture(x, layout, eps, strength):
    states = [x]
    for _ in range(4):
        if layout == "pre":
            x = add(x, branch(ln(x, eps), strength))
        elif layout == "post":
            x = ln(add(x, branch(x, strength)), eps)
        else:
            raise ValueError(layout)
        states.append(x)
    return states + [ln(x, eps)]  # optional shared final norm, after layer 4


def response(layout, direction, eps, strength):
    before = capture(X, layout, eps, strength)
    after = capture(add(X, direction, DELTA), layout, eps, strength)
    return [add(b, a, -1) for a, b in zip(before, after, strict=True)]


def gains(layout, direction, eps, strength):
    changes = response(layout, direction, eps, strength)
    return [norm(row) / norm(changes[0]) for row in changes]


def number(v):
    return f"{v:10.4g}" if abs(v) > 1e-14 else f"{'~0':>10}"


def report(eps, strength):
    print(f"\nFour blocks, epsilon = {eps:g}, branch strength = {strength:g}")
    print("Gains are L2 changes divided by the input change. ~0 means at most 1e-14.")
    print("The last two columns are signed changes of feature 1, before and after the final norm.")
    print("Layout  Patch       " + " ".join(f"{h:>10}" for h in
                                         ("Input", "L1", "L2", "L3", "L4", "Final", "Raw 1", "Final 1")))
    for name in DIRECTIONS:
        for layout in ("pre", "post"):
            changes = response(layout, DIRECTIONS[name], eps, strength)
            values = [norm(d) / norm(changes[0]) for d in changes]
            values += [changes[-2][0], changes[-1][0]]
            print(f"{layout:<8}{name:<12}" + " ".join(number(v) for v in values))


def check():
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    assert all(norm(v) == math.sqrt(8) for v in DIRECTIONS.values())
    assert sum(TANGENT) == sum(a*b for a, b in zip(TANGENT, RADIAL)) == 0
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-8, abs_tol=2e-14)
    for eps in (1e-5, 0.25):
        # A constant shift cancels exactly in the first post block for these inputs.
        assert ln(X, eps) == ln(add(X, SHIFT, DELTA), eps)
        assert gains("post", SHIFT, eps, 0) == [1, 0, 0, 0, 0, 0]
        for direction in DIRECTIONS.values():
            pre = response("pre", direction, eps, 0)
            post = response("post", direction, eps, 0)
            assert all(row == pre[0] for row in pre[:5])
            assert pre[5] == post[1]
        # Independent analytic comparison for radial perturbations, at every depth.
        # An input with centered amplitude a leaves one norm with a / sqrt(a² + eps).
        base, shifted = 1.0, 1 + DELTA
        for measured in gains("post", RADIAL, eps, 0):
            assert close(measured, (shifted - base) / DELTA)
            base = base / math.sqrt(base**2 + eps)
            shifted = shifted / math.sqrt(shifted**2 + eps)
        # A tangent is orthogonal to the centered input and has the same length.
        a = 1 / math.sqrt(1 + eps)
        b = 1 / math.sqrt(1 + eps + DELTA**2)
        assert close(gains("post", TANGENT, eps, 0)[1], math.hypot(a-b, DELTA*b)/DELTA)
        # Check the infinitesimal response separately from the finite patch.
        h = 1e-5
        for direction, expected in ((SHIFT, 0), (RADIAL, eps/(1+eps)**1.5),
                                    (TANGENT, 1/math.sqrt(1+eps))):
            upper = ln(add(X, direction, h), eps)
            lower = ln(add(X, direction, -h), eps)
            actual = norm(add(upper, lower, -1)) / (2*h*norm(direction))
            assert abs(actual-expected) < 1e-9
        # The pre branch sees exactly the same centered input under a shift.
        weak = gains("pre", SHIFT, eps, 0.1)
        assert all(close(v, 1.0) for v in weak[:5]) and close(weak[5], 0)
        assert gains("post", SHIFT, eps, 0.1)[1] > 0.01
        # RMS normalization keeps the mean and does not share the shift identity.
        def rms(x):
            return tuple(v / math.sqrt(mean([y*y for y in x]) + eps) for v in x)
        assert norm(add(rms(add(X, SHIFT, DELTA)), rms(X), -1)) > 0.1
    assert gains("post", RADIAL, 0.25, 0)[1] > 1000*gains("post", RADIAL, 1e-5, 0)[1]
    assert round(100 * gains("post", SHIFT, 1e-5, 0.1)[4], 2) == 6.51
    print("PASS  matched directions, four layers, shared readout, derivatives and weak branches.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Track one patch through four residual blocks.")
    p.add_argument("--epsilon", type=float, default=1e-5)
    p.add_argument("--branch", type=float, default=0.0, help="F(z) = strength × alternating signs × tanh(z)")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not 1e-12 <= args.epsilon <= 1 or not 0 <= args.branch <= 1:
        p.error("Use epsilon in [1e-12, 1] and branch strength in [0, 1].")
    print("X =", X)
    print("Perturb one eight-feature patch by 1/8 times a direction.")
    print("Shift = all ones, radial = X minus its mean, tangent = alternating +1 and -1.")
    print("Pre = x + F(LN(x)). Post = LN(x + F(x)). F(z) = strength × tangent × tanh(z).")
    settings = [(args.epsilon, args.branch)]
    if args.check:
        settings.extend([(1e-5, 0.0), (0.25, 0.0), (1e-5, 0.1)])
    for e, s in dict.fromkeys(settings):
        report(e, s)
    if args.check:
        check()
