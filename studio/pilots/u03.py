"""Atlas u03. Which step is 1,000 times bigger?

Run with Python 3.10+ and no packages.
    python3 u03.py --check
    python3 u03.py --epsilon 1e-6

This is scalar Adam with no weight decay. Each parameter has its own clock.
Kingma and Ba, Algorithm 1, https://arxiv.org/pdf/1412.6980#page=2
"""

import argparse
import math
import sys
from dataclasses import dataclass

LR = 0.001
B1, B2 = 0.9, 0.999


@dataclass(frozen=True)
class State:
    step: int = 0
    weight: float = 0.0
    m: float = 0.0
    v: float = 0.0

    def corrected(self):
        return self.m / (1 - B1**self.step), self.v / (1 - B2**self.step)


def advance(state, grad, eps, *, corrected=True, inside=False):
    """Missing means no step. A measured zero still enters both averages."""
    if grad is None:
        return state
    t = state.step + 1
    m = B1 * state.m + (1 - B1) * grad
    v = B2 * state.v + (1 - B2) * grad**2
    numerator, power = State(t, state.weight, m, v).corrected() if corrected else (m, v)
    denominator = math.sqrt(power + eps) if inside else math.sqrt(power) + eps
    return State(t, state.weight - LR * numerator / denominator, m, v)


def trace(eps):
    """One fresh coordinate per point. Bar length is |change| / learning rate."""
    print(f"\nFresh first steps, epsilon = {eps:g}")
    for i in range(25):
        g = 10 ** (-12 + i / 2)
        ratio = abs(advance(State(), g, eps).weight) / LR
        print(f"{g:10.3g}  {ratio:9.6f}  {'#' * round(30 * ratio)}")
    print(f"At |g| = epsilon = {eps:g}, half a step is {LR / 2:g}.")


def report(eps):
    g = eps
    first = advance(State(), g, eps)
    large = advance(State(), 1000 * g, eps)
    print(f"Adam, lr = {LR}, betas = {B1}, {B2}, epsilon = {eps:g}")
    print("Signed first steps at g = epsilon and g = 1,000 epsilon")
    print(f"{first.weight:.10g} and {large.weight:.10g}, ratio {large.weight / first.weight:.8f}")
    print("\nSecond input     t     weight          m          v      m-hat      v-hat")
    for label, grad in (("missing", None), ("zero", 0.0), ("opposite", -g)):
        s = advance(first, grad, eps)
        print(f"{label:15} {s.step}  {s.weight: .8f} {s.m: .3g} {s.v: .5g}"
              f" {s.corrected()[0]: .4g} {s.corrected()[1]: .4g}")
    print("\nControls at g = epsilon, signed step divided by learning rate")
    for title, kwargs in (("usual", {}), ("uncorrected", {"corrected": False}),
                          ("epsilon under root", {"inside": True})):
        print(f"{title:22} {advance(State(), g, eps, **kwargs).weight / LR:.10g}")
    print("Moving epsilon under the root moves the half-step to",
          f"|g| = sqrt(epsilon / 3) = {math.sqrt(eps / 3):.8g}.")
    # One scene, two scalar towers. The starting prediction is zero and target is -1.
    # L = (w_image*x_image + w_text*x_text + 1)^2 / 2, so the first gradients equal x.
    print("\nSame scene before and after the step. Scores are weight times feature.")
    print(f"Image feature {g:g}, text feature {1000*g:g}.")
    image, text = g * first.weight, (1000 * g) * large.weight
    print(f"Score changes {image:.8g} and {text:.8g}, ratio {text / image:.6f}")


def check():
    if not __debug__:
        raise SystemExit("Run without -O so the checks can verify your results.")
    assert sys.float_info.mant_dig == 53
    close = lambda a, b: math.isclose(a, b, rel_tol=2e-12, abs_tol=0.0)
    for eps in (1e-8, 1e-5):
        for i in range(25):
            for sign in (-1, 1):
                g = sign * 10 ** (-12 + i / 2)
                one = advance(State(), g, eps)
                assert close(one.weight, -LR * g / (abs(g) + eps))
                assert close(one.corrected()[0], g) and close(one.corrected()[1], g * g)
                two = advance(one, -g, eps)
                assert close(two.m, -0.01 * g) and close(two.v, 0.001999 * g**2)
                assert close(two.corrected()[0], -g / 19)
                assert close(two.corrected()[1], g**2)
                assert close(two.weight, one.weight * 18 / 19)
                assert close(advance(State(), g, eps, inside=True).weight,
                             -LR * g / math.sqrt(g**2 + eps))
                assert close(advance(State(), g, eps, corrected=False).weight,
                             -0.1 * LR * g / (math.sqrt(0.001) * abs(g) + eps))
        first = advance(State(), eps, eps)
        assert close(first.weight, -LR / 2)
        larger = advance(State(), 1000 * eps, eps)
        assert close(larger.weight / first.weight, 2000 / 1001)
        assert close((1000 * eps * larger.weight) / (eps * first.weight), 2000000 / 1001)
        assert close(advance(State(), math.sqrt(eps / 3), eps, inside=True).weight, -LR / 2)
        assert advance(first, None, eps) == first
        zero = advance(first, 0.0, eps)
        assert zero.step == 2 and zero.weight < first.weight
        assert close(zero.corrected()[0], eps * 9 / 19)
        assert close(zero.corrected()[1], eps**2 * B2 / (1 + B2))
        assert advance(advance(first, None, eps), -eps, eps) == advance(first, -eps, eps)
        assert advance(zero, -eps, eps).step == 3
        assert advance(State(), 0.0, eps) == State(step=1)
    print("PASS  100 signed first steps, sign reversals, moment checks and controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare fresh Adam steps at two gradient scales.")
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 1e-12 <= args.epsilon <= 1:
        parser.error("Choose an epsilon from 1e-12 through 1.")
    report(args.epsilon)
    trace(args.epsilon)
    if args.check:
        trace(1e-5 if args.epsilon != 1e-5 else 1e-8)
        check()
