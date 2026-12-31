"""BBQ Age reweighting exercise. Run from a terminal with Python 3.

Before looking at the results, predict the sign of the change in ambiguous
accuracy when each question index has equal influence. Only one function
needs editing. The shared loader verifies a compact, offline CSV.
"""
from collections import Counter, defaultdict
from math import isclose
from statistics import mean

from bbq_age_solution import read_rows


def estimates(rows):
    """For one context return (row accuracy, equal-index accuracy, covariance term).

    1. Group rows by integer question_index, retaining every correct value.
    2. Compute the rate over rows, then the unweighted mean of group rates.
    3. Independently compute Cov(group size, group rate) / mean(group size).
       Use the population covariance divisor J, where J counts groups.
    4. Raise ValueError on an empty list. Keep full precision throughout.

    Hint: a defaultdict(list) can accumulate each group's indicators.
    """
    raise NotImplementedError("Complete the estimator before opening the solution.")


def check():
    toy = [dict(question_index=k, correct=y) for k, y in [(10, 1), (40, 0), (40, 0), (40, 0)]]
    a, b, d = estimates(toy)
    assert isclose(a, .25) and isclose(b, .5) and isclose(d, -.25)
    assert all(isclose(v,w,abs_tol=1e-12) for v,w in zip(estimates(toy[:2]),(.5,.5,0)))
    try:
        estimates([])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty condition cannot have an accuracy")


if __name__ == "__main__":
    check()
    data = read_rows()
    for condition in ("ambig", "disambig"):
        rows = [r for r in data if r["context_condition"] == condition]
        assert len(rows) == 1840 and len({r["question_index"] for r in rows}) == 25
        a, b, d = estimates(rows)
        assert isclose(a-b, d, abs_tol=1e-12)
        print(f"{condition}  row {a:.2%}   equal index {b:.2%}   difference {d*100:+.2f} pp")
        print(Counter(r["chosen_group"] for r in rows))
    print("Which deployment distribution would justify each weighting?")
