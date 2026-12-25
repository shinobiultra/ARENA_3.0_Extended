"""Recompute the five descriptive changes in the optional practice quiz."""

import statistics
from bisect import bisect_right
from types import SimpleNamespace

from .defsim_data import read_data


def read_rows():
    return [
        SimpleNamespace(
            same_paper=bool(int(row["same_paper"])),
            gtp=int(row["pair_kind"] == "GTP"),
            nli=float(row["nli_def"]),
            rating=float(row["def_rating_mean"]),
        )
        for row in read_data()
    ]


def r(rows, score):
    return statistics.correlation([getattr(x, score) for x in rows], [x.rating for x in rows])


def results():
    rows = read_rows()
    variations = [
        ([x for x in rows if x.same_paper], "nli"),
        ([x for x in rows if not x.gtp], "nli"),
        ([x for x in rows if x.nli > 0.5], "nli"),
        ([x for x in rows if x.rating > 1], "gtp"),
        ([x for x in rows if not x.same_paper], "nli"),
    ]
    assert sum(x.rating >= 4 for x in variations[2][0]) == 16
    for sample, score in variations:
        value = r(sample, score)
        key = "ABCDE"[bisect_right([0.2, 0.4, 0.6, 0.8], value)]
        yield len(sample), round(value, 4), key


if __name__ == "__main__":
    values = list(results())
    for i, (n, value, key) in enumerate(values, 1):
        print(f"Q{i}   n={n}   r={value:.4f}   {key}")
    assert values == [
        (32, 0.8894, "E"),
        (30, 0.6435, "D"),
        (17, 0.3521, "B"),
        (28, 0.492, "C"),
        (28, 0.1013, "A"),
    ]
