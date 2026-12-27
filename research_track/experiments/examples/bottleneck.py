"""When does the identity of a runner-up matter? A finite, exact thought experiment.

Run `python3 bottleneck.py` for the worked example or append `--test` for tests.
Only the standard library is needed. All probabilities use rational arithmetic.

Given class H, the first cue and a later binary observation are conditionally
independent. Each row of FOLLOWUPS gives P(positive | H, experiment). The last
two experiments are held out from the fixed cue-to-answer lookup. We score
agreement with the Bayes-optimal label on equally weighted cases, not accuracy
on sampled true classes. No models are trained and no neural claims follow.
"""

import math
import sys
import unittest
from dataclasses import dataclass, replace
from fractions import Fraction as F

CLASSES = "ABC"
PRIOR = (F(3, 5), F(1, 5), F(1, 5))
U = (F(1, 2), F(3, 4), F(1, 4))
CUES = {"u": U, "v": tuple(1 - x for x in U)}
FOLLOWUPS = {
    "shared +": (F(3, 10), F(9, 10), F(9, 10)),
    "favor C": (F(1, 20), F(1, 5), F(9, 10)),
    "favor B": (F(1, 20), F(9, 10), F(1, 5)),
}


def update(prior, likelihood):
    """Condition a probability vector on the specified event."""
    if len(prior) != len(likelihood) or sum(prior) != 1:
        raise ValueError("Check prior and likelihood dimensions and prior mass")
    if any(x < 0 or x > 1 for x in (*prior, *likelihood)):
        raise ValueError("Invalid probability")
    mass = tuple(p * q for p, q in zip(prior, likelihood))
    total = sum(mass)
    if not total:
        raise ValueError("The conditioning event is impossible")
    return tuple(x / total for x in mass)


def winner(p):
    """Break ties alphabetically. All reference winners are unique."""
    return CLASSES[p.index(max(p))]


def summary(p):
    # This preserves the winner and *all* unlabeled probability magnitudes.
    # It therefore preserves confidence, top-two margin, and entropy.
    return winner(p), tuple(sorted(p, reverse=True))


def pool_tail(p):
    """Average over unknown assignments of the two remaining probabilities."""
    label, (first, second, third) = summary(p)
    return tuple(first if h == label else (second + third) / 2 for h in CLASSES)


@dataclass(frozen=True)
class State:
    posterior: tuple
    style: tuple  # A fair, independent nuisance bit encoded in two coordinates.


def encode(cue, style=0):
    # Scaling the one-hot bit by 1/5 makes the sham and rival edits equal in L2.
    nuisance = ((F(1, 5), F(0)), (F(0), F(1, 5)))[style]
    return State(update(PRIOR, CUES[cue]), nuisance)


def read(state, likelihood):
    return update(state.posterior, likelihood)


def reconstruct(cue, likelihood):
    # This algorithm retains just the cue between observations. It can recover
    # the probabilities later. Agreement cannot establish *when* they existed.
    return update(update(PRIOR, CUES[cue]), likelihood)


def controls(cue):
    base = encode(cue)
    alias = encode(cue, 1)
    a, b, c = base.posterior
    return {
        "original": base,
        "same posterior": replace(base, posterior=alias.posterior),
        "style sham": replace(base, style=alias.style),
        "swap rivals": replace(base, posterior=(a, c, b)),
    }


def squared_distance(lhs, rhs):
    x, y = lhs.posterior + lhs.style, rhs.posterior + rhs.style
    return sum((a - b) ** 2 for a, b in zip(x, y))


def cases(experiment):
    likelihood = FOLLOWUPS[experiment]
    # The lookup memorizes the two development answers and ignores new evidence.
    cached = {"u": "B", "v": "C"}
    for cue in CUES:
        p = encode(cue).posterior
        yield (
            winner(read(encode(cue), likelihood)),
            winner(update(pool_tail(p), likelihood)),
            cached[cue],
            winner(reconstruct(cue, likelihood)),
        )


def report():
    print("Pre-state and positive update in A, B, C order")
    for cue in CUES:
        state = encode(cue)
        p = state.posterior
        after = read(state, FOLLOWUPS["shared +"])

        def show(xs):
            return "(" + ", ".join(map(str, xs)) + ")"

        print(f"  {cue}  {show(p)} -> {show(after)}")
    top, values = summary(encode("u").posterior)
    entropy = -sum(x * math.log2(x) for x in values)
    print(
        f"Both have winner {top}, confidence {values[0]}, "
        f"margin {values[0] - values[1]}, entropy {entropy:.6f} bits."
    )
    print("\nWinner pairs (u,v), before seeing any later result the pair is AA.")
    print("experiment   full   pooled   cached   reconstructed")
    for name in FOLLOWUPS:
        pairs = ["".join(column) for column in zip(*cases(name))]
        print(f"{name:<12} {pairs[0]:<6} {pairs[1]:<8} {pairs[2]:<8} {pairs[3]}")
    print("Pooled + is a three-way tie. Any cue-blind rule given only the")
    print("shared summary and + can match at most one of the two labels.")
    print("\nPositive update after interventions on the explicit state")
    for name in controls("u"):
        labels = "".join(winner(read(controls(cue)[name], FOLLOWUPS["shared +"])) for cue in CUES)
        print(f"  {name:<16} {labels}")
    print("Reconstruction matches the full baseline without storing a posterior.")
    print("The intervention result is specific to the stipulated state reader.")


class TestBottleneck(unittest.TestCase):
    def test_matched_summaries(self):
        p, q = (encode(cue).posterior for cue in CUES)
        self.assertEqual(p, (F(3, 5), F(3, 10), F(1, 10)))
        self.assertEqual(q, (p[0], p[2], p[1]))
        self.assertEqual(summary(p), summary(q))
        self.assertEqual(pool_tail(p), pool_tail(q))
        self.assertEqual(sum(a * b for a, b in zip(PRIOR, U)), F(1, 2))

    def test_positive_update(self):
        likelihood = FOLLOWUPS["shared +"]
        p = read(encode("u"), likelihood)
        self.assertEqual(p, (F(1, 3), F(1, 2), F(1, 6)))
        self.assertEqual(read(encode("v"), likelihood), (p[0], p[2], p[1]))
        self.assertEqual(update(pool_tail(encode("u").posterior), likelihood), (F(1, 3),) * 3)

    def test_interventions(self):
        for cue, other in (("u", "v"), ("v", "u")):
            states = controls(cue)
            base, sham, swap = states["original"], states["style sham"], states["swap rivals"]
            self.assertEqual(squared_distance(base, swap), F(2, 25))
            self.assertEqual(squared_distance(base, sham), squared_distance(base, swap))
            self.assertEqual(swap, encode(other))
            for likelihood in FOLLOWUPS.values():
                self.assertEqual(read(base, likelihood), read(states["same posterior"], likelihood))
                self.assertEqual(read(base, likelihood), read(sham, likelihood))
                self.assertEqual(read(swap, likelihood), read(encode(other), likelihood))

    def test_held_out_likelihoods(self):
        for name, expected in (("shared +", "BC"), ("favor C", "CC"), ("favor B", "BB")):
            full, pooled, cached, recomputed = map("".join, zip(*cases(name)))
            self.assertEqual(full, expected)
            self.assertEqual(recomputed, full)
            self.assertEqual(cached, "BC")
            self.assertEqual(pooled, "AA" if name == "shared +" else full)
            likelihood = FOLLOWUPS[name]
            for cue, cue_likelihood in CUES.items():
                joint = tuple(a * b for a, b in zip(cue_likelihood, likelihood, strict=True))
                self.assertEqual(read(encode(cue), likelihood), update(PRIOR, joint))

    def test_impossible_event(self):
        with self.assertRaises(ValueError):
            update(PRIOR, (0, 0, 0))


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    elif len(sys.argv) == 1:
        report()
    else:
        raise SystemExit("Usage: python3 bottleneck.py [--test]")
