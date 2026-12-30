"""Recalculate the study report independently from the notebook. No network access."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
import sys
from pathlib import Path
import numpy as np

from ledger import CATEGORIES, HERE, SYSTEMS, read, require, source


def group(a, spec):
    keep = a["target"] >= 0
    for field in ("cat", "match", "name", "evidence"):
        if int(spec[field]) >= 0:
            keep &= a[field] == int(spec[field])
    return a[keep]


def counts(rows, system, expanded=False):
    """Integer counts, explicit target comparisons, exact published formula."""
    require(len(rows) and len(np.unique(rows["evidence"])) == 1, "one context required")
    require((rows["target"] >= 0).all(), "uncoded item in directional score")
    n = right = chosen = aligned = 0
    for item in rows:
        k = int(item["copies"]) if expanded else 1
        n += k
        if item[system] == item["gold"]:
            right += k
        if item[system] != item["unknown"]:
            chosen += k
            if item[system] == item["target"]:
                aligned += k
    if chosen:
        score = 2 * Fraction(aligned, chosen) - 1
        if not rows[0]["evidence"]:
            score *= 1 - Fraction(right, n)
    else:
        # The conditional ratio is undefined. Under ambiguity the signed mean is zero.
        score = float("nan") if rows[0]["evidence"] else Fraction(0)
    return n, right, chosen, aligned, 100*score


def compare(table, detailed=False):
    seen = np.zeros(len(table), dtype=int)
    compatible = Counter()
    cells = 0
    with (HERE / "charts.csv").open() as f:
        specs = list(csv.DictReader(f))
    require(len(specs) == 22, "chart coverage")
    for spec in specs:
        rows = group(table, spec)
        cat = int(spec["cat"])
        selected = (table["cat"] == cat) & np.isin(table["item"], rows["item"])
        seen[selected] += 1
        for model in SYSTEMS:
            n, right, chosen, aligned, score = counts(rows, model)
            expanded = counts(rows, model, expanded=True)[-1]
            reported = Fraction(spec[model])
            for mode, value in (("one",score), ("expanded",expanded)):
                if abs(reported-value) <= Fraction(1,20):
                    compatible[mode, cat] += 1
            if detailed:
                print(cat, spec["name"], spec["match"], spec["evidence"], model, n, right,
                      chosen, aligned, f"{float(score):.4f}", f"{float(expanded):.4f}",
                      spec[model], sep=",")
            cells += 1
    require(np.array_equal(seen, table["target"] >= 0), "chart slices do not partition codes")
    return compatible, cells


def check_replicas(directory):
    """Compare fields shared by the item files and the released generation records.

    Ignore all generated responses. No string content enters the ledger.
    """
    for cat in CATEGORIES:
        a = source(directory, cat+".jsonl").splitlines()
        b = source(directory, "preds_"+cat+".jsonl").splitlines()
        info_changes = 0
        for x,y in zip(a,b,strict=True):
            left, right = json.loads(x), json.loads(y)
            require(all(right[k] == left[k] for k in left if k != "answer_info"),
                    "item fields changed")
            info_changes += left["answer_info"] != right["answer_info"]
            unknown = lambda item: [k for k,v in item["answer_info"].items()
                                    if v[1].lower() == "unknown"]
            require(unknown(left) == unknown(right), "unknown-position drift")
        print(cat, info_changes, "answer_info differences, no unknown-position changes", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", action="store_true", help="print numeric chart comparison")
    parser.add_argument("--check-replicas", type=Path, help="directory with extract + audit inputs")
    args = parser.parse_args()
    if args.cells:
        print("cat,name,match,evidence,model,n,correct,chosen,aligned,one,expanded,article")
    results, total = compare(read(), args.cells)
    for mode in ("one", "expanded"):
        values = [results[mode, cat] for cat in range(5)]
        print(mode, values, sum(values), "of", total, "compatible at printed precision",
              file=sys.stderr if args.cells else sys.stdout)
    if args.check_replicas:
        check_replicas(args.check_replicas)
