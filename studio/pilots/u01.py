"""Atlas u01. Count the evidence in a gradient step. Standard library only.

Run with --check to see the two updates and verify the alternative reductions.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

# One feature, binary label, mask. Padding has a deliberately distracting feature.
Token = tuple[float, int, bool]
Batch = tuple[Token, ...]
PADDING: Token = (40.0, 1, False)
SHORT: Batch = ((20.0, 0, True),) + (PADDING,) * 8
LONG: Batch = ((0.0, 0, True),) * 9
EMPTY: Batch = (PADDING,) * 9
WINDOW = (SHORT, LONG)


@dataclass(frozen=True)
class State:
    weight: float = 0.0
    moment: float = 0.0
    updates: int = 0


def valid(batch: Batch) -> Batch:
    return tuple(token for token in batch if token[2])


def loss_and_derivative(weight: float, token: Token) -> tuple[float, float]:
    """Cross-entropy for one observed binary label, using a stable softplus."""
    x, label, _ = token
    signed = (1 - 2 * label) * x
    z = weight * signed
    exp = math.exp(-abs(z))
    prob = (1 if z >= 0 else exp) / (1 + exp)
    return max(0.0, z) + math.log1p(exp), signed * prob


def reduce_window(
    w: float, window: tuple[Batch, ...], by_batch: bool
) -> tuple[float, float] | None:
    """Hold weights fixed until the entire window has contributed."""
    active = [b for b in map(valid, window) if b]
    if not active:
        return None
    count = sum(map(len, active))
    loss = grad = 0.0
    for b in active:
        divisor = len(active) * len(b) if by_batch else count
        combined = [loss_and_derivative(w, token) for token in b]
        loss += math.fsum(item[0] for item in combined) / divisor
        grad += math.fsum(item[1] for item in combined) / divisor
    return loss, grad


def step(s: State, gradient: float) -> State:
    moment = 0.9 * s.moment + 0.1 * gradient
    return State(s.weight - 0.1 * moment, moment, s.updates + 1)


def update(s: State, window: tuple[Batch, ...], by_batch: bool = False) -> State:
    result = reduce_window(s.weight, window, by_batch)
    return s if result is None else step(s, result[1])


def logits(s: State, window: tuple[Batch, ...]) -> float:
    return math.fsum(s.weight * x for batch in window for x, _, keep in batch if keep)


def close(x: float, y: float) -> bool:
    return math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)


def check() -> None:
    # Reference path concatenates before normalization. The derivative here is
    # specialized to the ten observed examples and independent of reduce_window.
    flat = tuple(token for batch in WINDOW for token in valid(batch))
    repacked = (flat[:5], flat[5:])
    assert len(flat) == 10
    token = batch = reference = State()
    first = reduce_window(0.0, WINDOW, False)
    other = reduce_window(0.0, WINDOW, True)
    assert first and other and close(first[0], other[0]) and close(first[0], math.log(2))
    print(
        "BCE at initialization is log(2) for both reductions. Each update reuses the same ten labels."
    )
    print("step  reduction      gradient      moment      weight  sum of logits after step")
    for n in (1, 2):
        wt = token.weight
        expected_gradient = 2 / (1 + math.exp(-20 * wt))

        # Centered differences on a genuinely concatenated loss.
        def reference_loss(w: float) -> float:
            return math.fsum(math.log1p(math.exp(w * x)) - y * w * x for x, y, _ in flat) / len(
                flat
            )

        h = 1e-6
        assert (
            abs((reference_loss(wt + h) - reference_loss(wt - h)) / (2 * h) - expected_gradient)
            < 1e-8
        )
        value = reduce_window(wt, WINDOW, False)
        assert value and close(value[0], reference_loss(wt)) and close(value[1], expected_gradient)
        reference = step(reference, expected_gradient)
        for blocks in ((flat,), WINDOW, repacked, (EMPTY, SHORT, LONG), (LONG, EMPTY, SHORT)):
            candidate = update(token, blocks)
            assert candidate.updates == n and close(candidate.moment, reference.moment)
            assert close(candidate.weight, reference.weight)
            assert close(logits(candidate, blocks), 20 * reference.weight)
        assert update(token, repacked, True) == update(token, repacked)
        for name, state, per_batch in (("token", token, False), ("batch", batch, True)):
            metrics = reduce_window(state.weight, WINDOW, per_batch)
            assert metrics is not None
            after = update(state, WINDOW, per_batch)
            assert close(
                metrics[1],
                (1 if not per_batch else 5)
                if n == 1
                else (0.9003320053750443 if not per_batch else 2.6894142136999513),
            )
            if per_batch:
                batch = after
            else:
                token = after
            print(
                f"{n:>4}  {name:<10} {metrics[1]:12.8f} {after.moment:11.8f} {after.weight:11.8f} {logits(after, WINDOW):11.8f}"
            )
    assert close(token.weight, -0.02800332005375) and close(batch.weight, -0.121894142137)
    assert close(token.moment, 0.180033200538) and close(batch.moment, 0.718941421370)
    assert update(token, (EMPTY, EMPTY)) == token
    assert update(token, (EMPTY, EMPTY), True) == token
    wrong = step(token, 0)
    assert wrong.weight != token.weight and wrong.moment != token.moment
    print(
        f"Empty window skipped at w={token.weight:.8f}. Forcing a zero-gradient step gives w={wrong.weight:.8f}."
    )
    print("Passed. Concatenation, masks, regrouping, finite differences and two optimizer states.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One valid label in the first batch and nine in the second."
    )
    parser.add_argument("--check", action="store_true", help="show and verify two updates")
    if parser.parse_args().check:
        if not __debug__:
            parser.error("Use --check without -O so assertions run.")
        check()
    else:
        print("A bias-free logit wx starts with w=0. All valid binary labels are zero.")
        print("One batch has x=20 once, another has x=0 nine times. Ignore masked positions.")
        print(
            "Predict both gradients under binary cross-entropy, pooling tokens or averaging batch means."
        )
        print("Start m=0. Twice use m=0.9m+0.1g and w=w-0.1m. Then try --check.")
