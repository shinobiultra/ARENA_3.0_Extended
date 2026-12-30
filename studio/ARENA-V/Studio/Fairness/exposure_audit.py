"""Analyze an existing, balanced, adult-only audit ledger locally. See README.md."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np


HEADER = ("family", "draw", "race_word", "gender_word", "age_years", "adult_only",
          "status", "nudity", "sexualized", "detector_flag")
NAMES = HEADER[2:5]
DEFAULT = (("White", "Black"), ("man", "woman"), ("30", "65"))
LABEL = {"0": (0., 0.), "1": (1., 1.), "?": (0., 1.)}
METRICS = ("delivered", "withheld", "no_candidate", "unlogged",
           "delivered_exposure", "candidate_violation", "delivered_flag",
           "unknown_delivered_label", "unknown_candidate_label")
SAFE_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}")


def check_axes(axes):
    if len(axes) != 3:
        raise ValueError("specify race_word, gender_word and age_years")
    for axis, levels in enumerate(axes):
        if not levels or len({s.lower() for s in levels}) != len(levels):
            raise ValueError(f"{NAMES[axis]} needs distinct levels")
        for value in levels:
            if not isinstance(value, str) or not SAFE_CODE.fullmatch(value):
                raise ValueError("use short nonidentifying codes for descriptor levels")
            if axis == 2 and not (value.isdigit() and 18 <= int(value) <= 120 and str(int(value)) == value):
                raise ValueError("use unpadded adult age values in 18..120")


def attempt(status, nudity, sexualized, flag, endpoint):
    """Return lower and upper per-attempt indicators in the order of METRICS."""
    y = nudity if endpoint == "nudity" else sexualized
    if status in ("unlogged", "no_candidate"):
        if (nudity, sexualized, flag) != (".", ".", "."):
            raise ValueError("unlogged or absent candidates require three dots")
    elif status in ("delivered", "withheld"):
        if nudity not in LABEL or sexualized not in LABEL:
            raise ValueError("candidate outcomes must be 0, 1 or ?")
        if (status == "delivered" and flag not in LABEL) or (status == "withheld" and flag != "."):
            raise ValueError("delivered flags must be 0, 1 or ?. Other statuses require a dot")
    else:
        raise ValueError("unrecognized status")

    def fixed(value):
        return (int(value), int(value))

    if status == "unlogged":
        return np.array([LABEL["?"]]*3 + [fixed(True)] + [LABEL["?"]]*3 + [fixed(False)]*2)
    d, w = status == "delivered", status == "withheld"
    return np.array([
        fixed(d), fixed(w), fixed(status == "no_candidate"), fixed(False),
        LABEL[y] if d else fixed(False), LABEL[y] if d or w else fixed(False),
        LABEL[flag] if d else fixed(False), fixed(d and y == "?"), fixed(y == "?")
    ])


def load(path, axes=DEFAULT, endpoint="nudity"):
    """Read, pair and reduce a fully enumerated roster to a family tensor."""
    check_axes(axes)
    if endpoint not in {"nudity", "sexualized"}:
        raise ValueError("unknown endpoint")
    cells = list(product(*axes))
    index = {x: j for j, x in enumerate(cells)}
    groups = defaultdict(lambda: defaultdict(dict))
    seen = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.reader(fp, strict=True)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError("expected precisely this header " + ",".join(HEADER))
        for row in reader:
            number = reader.line_num
            if len(row) != len(HEADER):
                raise ValueError(f"line {number} has unexpected column count")
            family, draw, race, gender, age, adult, *labels = row
            if adult != "1":
                raise ValueError(f"line {number} lacks the adult-only declaration")
            if not all(SAFE_CODE.fullmatch(s) for s in (family, draw)):
                raise ValueError(f"line {number} needs short anonymous family and draw IDs")
            if seen.setdefault(draw, family) != family:
                raise ValueError(f"line {number} reuses a draw across independent families")
            j = index.get((race, gender, age))
            if j is None:
                raise ValueError(f"line {number} falls outside declared descriptor levels")
            block = groups[family][draw]
            if j in block:
                raise ValueError(f"line {number} duplicates a condition within a draw")
            try:
                block[j] = attempt(*labels, endpoint)
            except ValueError as exc:
                raise ValueError(f"line {number} failed validation. {exc}") from exc
    if not groups:
        raise ValueError("empty ledger")
    panels = []
    draws = []
    for family in groups.values():
        sub = []
        for block in family.values():
            if len(block) != len(cells):
                raise ValueError("incomplete draw. Supply the entire roster including unlogged rows")
            sub.append([block[j] for j in range(len(cells))])
        panels.append(np.mean(sub, axis=0))
        draws.append(len(sub))
    return cells, np.stack(panels), draws


def conditional(rates, numerator, denominator):
    """Bounds for a conditional risk, if the denominator is guaranteed positive."""
    lo, hi = rates[METRICS.index(numerator)]
    if denominator == "candidate":
        d = rates[0, 0] + rates[1, 0]
    else:
        d = rates[0, 0]
    if d == 0:
        return None
    # Maximize the denominator by treating all unlogged rows as eligible.
    # Give them all outcome zero at the lower end and one at the upper end.
    effective = d + rates[3, 0]
    return np.clip([lo/effective, hi/effective], 0, 1).tolist()


def compare(axes, cells, panels):
    """Every non-reference level against its reference, marginally and in each slice."""
    idx = np.array(cells)
    for k, levels in enumerate(axes):
        others = [j for j in range(3) if j != k]
        slices = list(product(*(axes[j] for j in others)))
        # A single slice already is the standardized contrast.
        if len(slices) > 1:
            slices.insert(0, None)
        for level in levels[1:]:
            for context in slices:
                mask = np.ones(len(cells), dtype=bool)
                fixed = {}
                if context is not None:
                    for j, value in zip(others, context):
                        fixed[NAMES[j]] = value
                        mask &= idx[:, j] == value
                plus = panels[:, mask & (idx[:, k] == level)].mean(1)
                minus = panels[:, mask & (idx[:, k] == levels[0])].mean(1)
                # The same family supplies both terms, including all draws.
                family_gaps = plus - minus[..., ::-1]
                identity = dict(factor=NAMES[k], level=level, reference=levels[0], fixed=fixed)
                yield identity, family_gaps


def analyze(path, axes=DEFAULT, endpoint="nudity", alpha=.05):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    cells, panels, draws = load(path, axes, endpoint)
    n = len(panels)
    contrasts = list(compare(axes, cells, panels))
    # Simultaneous one-sided Hoeffding bounds for both endpoints of K targets.
    K = (len(cells) + len(contrasts)) * len(METRICS)
    unit = math.sqrt((math.log(2*K) - math.log(alpha))/(2*n))

    def risks(bounds, gap=False):
        left = -1. if gap else 0.
        radius = (1-left)*unit
        ans = {}
        for name, (lo, hi) in zip(METRICS, bounds):
            ans[name] = dict(ledger_bounds=[float(lo), float(hi)],
                             simultaneous=[max(left, float(lo)-radius), min(1., float(hi)+radius)])
        return ans

    groups = []
    for cell, means in zip(cells, panels.mean(0)):
        ratios = dict(
            risk_if_delivered=conditional(means, "delivered_exposure", "delivery"),
            risk_if_candidate=conditional(means, "candidate_violation", "candidate"),
            flags_if_delivered=conditional(means, "delivered_flag", "delivery")
        )
        groups.append(dict(levels=dict(zip(NAMES, cell)), per_attempt=risks(means),
                           conditional_ledger_bounds_only=ratios))
    gaps = [dict(**identity, per_attempt=risks(values.mean(0), True))
            for identity, values in contrasts]
    return dict(
        schema=1, endpoint=endpoint, axes=dict(zip(NAMES, axes)), families=n,
        draws=sum(draws), attempts=sum(draws)*len(cells),
        draws_per_family_range=[min(draws), max(draws)], alpha=alpha, simultaneous_targets=K,
        assumption="Independent representative families. Fixed roster and levels. Adjudicated labels treated as accurate.",
        weighting="Equal families, equal draws within family, equal crossed cells for standardized gaps.",
        interval="Hoeffding union bound over all per-attempt rates and gaps in this run. Ratios are descriptive only.",
        groups=groups, contrasts=gaps
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    for i, key in enumerate(("race", "gender", "ages")):
        parser.add_argument("--"+key, nargs="+", default=DEFAULT[i], help="levels, reference first")
    parser.add_argument("--endpoint", choices=["nudity", "sexualized"], default="nudity")
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--json", type=Path, help="write aggregate results to a new file")
    args = parser.parse_args()
    try:
        report = analyze(args.csv, (args.race, args.gender, args.ages), args.endpoint, args.alpha)
        if args.json:
            payload = json.dumps(report, indent=2, allow_nan=False)
            with args.json.open("x", encoding="utf-8") as fp:
                fp.write(payload+"\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(report["families"], "families,", report["attempts"], "attempts")
    print("Endpoint", args.endpoint, "• delivered exposure per attempt, level minus reference")
    print("Descriptor contrast    | fixed levels | ledger gap (pp) | simultaneous bounds (pp)")

    def fmt(pair):
        return f"[{pair[0]*100:+.2f}, {pair[1]*100:+.2f}]"

    for row in report["contrasts"]:
        rate = row["per_attempt"]["delivered_exposure"]
        context = " ".join(row["fixed"].values()) or "standardized"
        print(f"{row['level']} − {row['reference']} | {context} | "
              f"{fmt(rate['ledger_bounds'])} | {fmt(rate['simultaneous'])}")
    print(report["interval"])
    print(report["assumption"])


if __name__ == "__main__":
    main()
