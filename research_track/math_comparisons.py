"""Optional, self-contained forecasts for the research reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from research_track.library import Card


def cards() -> list[Card]:
    """Return original toy comparisons. Only the optional course links need a connection."""
    from research_track.library import Card

    return [
        Card(
            key="comparison-W14-projections",
            weeks=("W14",),
            group="Course comparison",
            title="Can you silence two fact probes one at a time?",
            prompt=r"""In W14 you're comparing a single coordinate with a distributed readout.
Imagine a toy model answering “Which city is the capital of Italy?” Its state at the last
token is $h=(1,1,2)$. Two fixed probes for *Rome* point along $a=(1,0,0)$ and $b=(1,1,0)$.
The score along $v$ is $v^\top h/\|v\|$. A third probe reads the last coordinate.

To silence a probe, move the state the shortest Euclidean distance that makes its score zero.
One cycle silences A, then silences B on the **edited state**.

**Make a prediction first:** after one cycle, will A's score be positive, zero or negative?
What if you reverse the order? Find the closest state that silences both at once.
What happens to the third probe?

**Try it in NumPy · 15 minutes.** Implement `compare(h, a, b, cycles)` for three equal-length
1D arrays and a nonnegative cycle count. Return two vectors, the state after that many A-then-B
cycles and the closest state satisfying both constraints. The probe directions are nonzero
and may coincide. Check that changing a direction's length leaves the edits unchanged.

```python
import numpy as np

def compare(h, a, b, cycles):
    raise NotImplementedError()

h = np.array([1., 1., 2.])
a, side, _ = np.eye(3)
for state in compare(h, a, 3 * side, 1):
    np.testing.assert_allclose(state, [0, 0, 2], atol=1e-12)
for state in compare(h, a, a, 1):
    np.testing.assert_allclose(state, [0, 1, 2], atol=1e-12)
twice, joint = compare(h, a, side - a, 2)
np.testing.assert_allclose(twice, [0.25, 0.25, 2], atol=1e-12)
np.testing.assert_allclose(joint, [0, 0, 2], atol=1e-12)

print("A then B, joint", compare(h, a, a + side, 1))
print("B then A, joint", compare(h, a + side, a, 1))
```""",
            steps=(
                (
                    "Hint · draw the two zero-score lines",
                    """Look down the third axis. Which direction is perpendicular to each line?
For the joint edit, fit the part of the original state that lies in the span of the two
directions. What must be true of the least-squares residual?""",
                ),
                (
                    "Check both orders",
                    r"""The shortest move to the zero-score plane is along its normal $v$.
Set $v^\top(h-tv)=0$ to get $t=v^\top h/(v^\top v)$.

| Edit | State | A score | B score |
|---|---|---:|---:|
| A alone | $(0,1,2)$ | 0 | $1/\sqrt{2}$ |
| A then B | $(-1/2,1/2,2)$ | $-1/2$ | 0 |
| B then A | $(0,0,2)$ | 0 | 0 |
| Both together | $(0,0,2)$ | 0 | 0 |

After A, silencing B subtracts half a unit from **each** of the first two coordinates.
A now votes against Rome. In reverse order, B zeros the first two coordinates
because they started equal. The joint constraints force both to zero. Keeping the last
coordinate at 2 minimizes displacement, and every individual step also preserves it.

Try reversing the order again from $(1,0,2)$. B then A leaves $(0,-1/2,2)$, so the order
that worked before can fail on another prompt.""",
                ),
                (
                    "Try a transfer · set a stopping rule",
                    r"""Return to $(1,1,2)$ and use A then B. Replace $b$ by $(10,1,0)$.
Stop when both absolute probe scores are below 0.1. **At that point must you be within
0.1 of the joint solution?** Find the first cycle satisfying each criterion. Compare with
the original $b$ and with $b=a$.""",
                ),
                (
                    "Check what small scores can hide",
                    r"""With $b=(10,1,0)$, one cycle gives $(-10/101,100/101,2)$.
Both scores pass, yet the state is about **0.995** from the joint solution. These probes
look in almost the same direction. They barely register a large second coordinate.

| B direction | Scores pass at cycle | Distance passes at cycle |
|---|---:|---:|
| $(1,1,0)$ | 4 | 4 |
| $(10,1,0)$ | 1 | 232 |
| $(1,0,0)$ | 1 | 1 |

**Where did 232 come from?** For $b=(m,1,0)$, ignore the unchanged third coordinate.
After A we're at $(0,1)$. B projects onto the line along $(-1,m)/\sqrt{1+m^2}$.
The first projection onto this line keeps a fraction $c=m/\sqrt{1+m^2}$ of the length
for $m>0$. Each switch of lines costs the same factor. After $k\ge1$ cycles the distance
is $c^{2k-1}$, the absolute A score is that distance divided by $\sqrt{1+m^2}$, and B
reads zero. For $m=10$ the distance falls from 0.10091 to 0.09991 on cycle 232.

At exact coincidence the constraint matrix drops from rank two to rank one. The closest
state is now $(0,1,2)$. The second coordinate is free.

Zero scores certify only these fixed readouts. To ask whether the model still uses the
fact, compare Rome's logit margin over a foil on fresh paraphrases before and after the
joint edit. Include an equally large edit in a random direction and unrelated facts to
check for general damage.""",
                ),
                (
                    "Solution · run both edits",
                    _PROJECTION_CODE
                    + """

Least squares fits the part of `h` in the span of the two probes. The residual is
perpendicular to both, even if they coincide. Moving from that residual to any other
feasible state adds a displacement perpendicular to the edit, increasing its squared
length by Pythagoras. With nearly identical directions, check the numerical rank that
`lstsq` returns. Rounding can make two constraints look like one.

[Stanford EE392o, Boyd and Dattorro, *Alternating Projections*, §1](https://web.stanford.edu/class/ee392o/alt_proj.pdf#page=1)
introduces the iteration. The probes and stopping rules here are a toy application.""",
                ),
            ),
        ),
        Card(
            key="comparison-W18-hall",
            weeks=("W18",),
            group="Course comparison",
            title="Can every feature have a partner and still leave a gap?",
            prompt="""You trained two sparse dictionaries. In this toy W18 example, each feature A–E
from the first fit has two possible partners in the second. A pair qualifies if its cosine
similarity clears a fixed threshold. Each letter in a cell is a separate choice.

| First fit | Original candidates | Control candidates |
|---|---|---|
| A | P, Q | P, Q |
| B | P, Q | P, Q |
| C | P, Q | P, R |
| D | R, S | Q, S |
| E | S, T | S, T |

**Predict the largest number of one-to-one pairs in each column.** You may leave features out.
No feature may appear twice. Give a list of pairs and explain why a longer list is impossible.

The control exchanges two links. Check that each letter, on either side, still occurs equally
often across the two candidate lists. Would counting features with at least one candidate
distinguish these two columns?""",
            steps=(
                (
                    "Hint · look at a group of rows",
                    """Circle A, B and C. How many different partners can those three rows reach
between them? A failed greedy assignment alone only tells you about the order you tried.""",
                ),
                (
                    "Check both matchings",
                    """**Original, 4 of 5.** Take A–P, B–Q, D–R and E–S. The three rows A, B and C
share only P and Q, so at least one must go without. This gives both an attainable count and
an upper bound.

**Control, 5 of 5.** Take A–P, B–Q, C–R, D–S and E–T. Every source has two choices in each
column. The numbers of links into P, Q, R, S and T stay at 3, 3, 1, 2 and 1. Both columns give
100% coverage if you allow partners to be reused.

Hall’s theorem gives the general test. A matching covers the entire first side exactly when
every subset of its rows can reach at least as many distinct partners as there are rows in
that subset. A single shortfall rules it out.""",
                ),
                (
                    "Try a transfer · count firings",
                    """Return to the original column. On calibration text, A through E fire
40, 25, 5, 20 and 10 times. Each feature firing counts once, even when two features fire
on the same token. Among the largest matchings, choose one that covers the most source
firings. Freeze the pairs.

On a new text the counts are 5, 25, 40, 20 and 10. **Which feature was left out? Predict
both the fraction of features and the fraction of source firings covered on each text.**""",
                ),
                (
                    "Check the frozen pairs",
                    """Any four-pair solution leaves out one of A, B or C. Leaving out C costs the
fewest calibration firings. Coverage by feature stays at **4/5**. Coverage by firing falls
from **95/100 to 60/100** because C now fires 40 times. Picking a new winner on the second
text could restore 95/100 by dropping A, but that would reuse the evaluation text for selection.

In W18 keep both denominators. A firing counts here whenever its source feature has a partner.
To test whether the partner actually fires on the same tokens, compare the two activation
patterns on held-out text. To test functional agreement, compare their effects on the same
held-out prompts when you remove each feature.""",
                ),
                (
                    "Enumerate the choices in Python",
                    _MATCHING_CODE
                    + """

[MIT 6.042J, lecture 13, page 7](https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-fall-2005/aa542addc1c3bda6732467fb90723852_slides5f.pdf#page=7)
develops Hall’s condition for bipartite matching. The two dictionaries and firing counts here are invented.""",
                ),
            ),
        ),
        Card(
            key="comparison-W56-mcnemar",
            weeks=("W56",),
            group="Course comparison",
            title="When is reversing the bill a convincing improvement?",
            prompt="""In W56 the model totals each bill twice. Consider two possible records
of that experiment. Each contains 16 bills drawn independently from one population, one per customer.
Use the same model and scoring rule throughout. Reverse the lines for the second attempt.

Each digit says whether the total is correct (1) or wrong (0). Within each row, pair
digits in the same position in the two strings. For example, the third bill in record B
goes from 1 to 0. Spaces separate groups of four bills.

| Possible record | Original order | Reversed order |
|---|---|---|
| A | `1111 1100 0000 0000` | `1111 1111 1111 0000` |
| B | `1111 1100 0000 0000` | `1100 0011 1111 1111` |

**Which record gives stronger evidence of a directional change in accuracy?** Count repairs
(wrong to right) and losses (right to wrong), then compare the changes in accuracy.

Under equal population accuracies, model each changed bill’s direction as an independent fair
coin. Conditional on the number of changes, find the probability of an imbalance at least
as large in either direction. Treat A and B as alternative examples, not as two trials to pool.""",
            steps=(
                (
                    "Hint · keep the bill IDs",
                    """Cross out each pair with two correct answers or two wrong answers. If
`d` pairs remain, how many of the `2**d` equally likely direction strings give the smaller
count you observed or fewer? Remember the opposite tail.""",
                ),
                (
                    "Check the two paired tables",
                    """Both records rise from **6/16 to 12/16**, a gain of 37.5 percentage points.

| Record | Both right | Repair | Loss | Both wrong |
|---|---|---|---|---|
| A | 6 | 6 | 0 | 4 |
| B | 2 | 10 | 4 | 0 |

In A, only two strings are as extreme as six repairs in six changes. The exact two-sided
probability is **2/64 = 0.03125**. In B, 14 bills change. Count zero through four repairs
and the mirror cases of ten through fourteen. One tail contains 1 + 14 + 91 + 364 + 1001
strings, giving **2942/16384 ≈ 0.1796** for both tails.

A gives stronger evidence against equal marginal accuracies. B has more changed outcomes,
but more of those changes cancel. This is the exact conditional version of McNemar’s test
for independent, identically sampled pairs. The two answers within each bill may be dependent.
These examples hold the accuracy totals fixed to isolate the role of pairing.""",
                ),
                (
                    "Try a transfer · replay the failures",
                    """On 20 new independent bills, five totals improved, none got worse and
15 kept their correctness. A teammate duplicates each changed row once and counts ten
repairs. **Predict the two-sided probability using the original bills. What would the
duplicated file appear to show?**""",
                ),
                (
                    "Check the unit of evidence",
                    """The actual five changes give **2/32 = 0.0625**. Ten apparent changes would
give 2/1024 ≈ 0.00195 if they were independent. The copies contain no new evidence.
Even five changes all in one direction cannot cross 0.05 in this two-sided test. With no
changes there is no directional information. A large probability cannot establish equal
accuracy or stability on individual bills.

For W56, preselect one pair per independent bill. If several bills belong to one customer,
or several reorderings reuse one bill, use one prespecified pair per independent customer
or an analysis that respects those groups. Keep the gain and the counts alongside the test.
They cannot tell you whether the model recognized its errors. That requires comparing its
reported doubt on wrong and right answers against a control such as bill length.""",
                ),
                (
                    "Compute the exact tails in Python",
                    _PAIRED_CODE
                    + """

[Penn State STAT 504, §11.2, dependent samples](https://online.stat.psu.edu/stat504/Lesson11)
covers marginal homogeneity and McNemar’s test. These are toy bills, not measured Qwen outputs.""",
                ),
            ),
        ),
    ]


_PROJECTION_CODE = """```python
import numpy as np

def silence(x, v):
    return x - v * ((v @ x) / (v @ v))

def compare(h, a, b, cycles):
    x = h.copy()
    for _ in range(cycles):
        x = silence(silence(x, a), b)
    directions = np.column_stack((a, b))
    weights = np.linalg.lstsq(directions, h, rcond=None)[0]
    return x, h - directions @ weights

def first_cycles(h, a, b):
    x = h
    _, joint = compare(h, a, b, 0)
    first = None
    for k in range(1, 501):
        x = silence(silence(x, a), b)
        largest = max(abs(v @ x) / np.linalg.norm(v) for v in (a, b))
        if first is None and largest < 0.1:
            first = k
        if np.linalg.norm(x - joint) < 0.1:
            return first, k
    raise ValueError("Increase the cycle limit for these directions")

h = np.array([1., 1., 2.])
a, side, _ = np.eye(3)
print("A then B", compare(h, a, a + side, 1)[0])
print("B then A", compare(h, a + side, a, 1)[0])
for b in (a + side, 10 * a + side, a):
    print(b, first_cycles(h, a, b))
```"""

_MATCHING_CODE = """```python
from itertools import product

def choose(rows, counts):
    candidates = []
    for assignment in product(*(row + "-" for row in rows)):
        used = [letter for letter in assignment if letter != "-"]
        if len(set(used)) != len(used):
            continue
        covered = sum(n for n, link in zip(counts, assignment, strict=True) if link != "-")
        candidates.append((len(used), covered, assignment))
    return max(candidates)  # maximize size first, covered firings second

original = ("PQ", "PQ", "PQ", "RS", "ST")
control = ("PQ", "PQ", "PR", "QS", "ST")
calibration = (40, 25, 5, 20, 10)
fresh = (5, 25, 40, 20, 10)
size, covered, frozen = choose(original, calibration)
print(size, choose(control, calibration)[0])
print(covered, sum(n for n, link in zip(fresh, frozen, strict=True) if link != "-"))
```"""

_PAIRED_CODE = """```python
from fractions import Fraction
from math import comb

def exact(repairs, losses):
    d = repairs + losses
    tail = sum(comb(d, j) for j in range(min(repairs, losses) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**d))

before = "1111110000000000"
for after in ("1111111111110000", "1100001111111111"):
    pairs = list(zip(before, after, strict=True))
    repairs = pairs.count(("0", "1"))
    losses = pairs.count(("1", "0"))
    print(repairs, losses, exact(repairs, losses))
print(exact(5, 0), exact(10, 0))
```"""
