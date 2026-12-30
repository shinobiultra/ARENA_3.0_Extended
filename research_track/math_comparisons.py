"""Two optional, self-contained forecasts for the research reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from research_track.library import Card


def cards() -> list[Card]:
    """Return original toy comparisons. Only the optional course links need a connection."""
    from research_track.library import Card

    return [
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
