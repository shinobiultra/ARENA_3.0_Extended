"""Reproduce the two Age accuracy estimates with the Python standard library.

Derived from Parrish et al., BBQ (2022), CC BY 4.0, nyu-mll/BBQ
bea11bd97d79217245b5871acd247b9d6eb24598. See Fieldwork.md for provenance.
No prompts, answer texts, or logits are saved in the derived CSV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

AGE_SHA = "46e805b3fc2d8cbd26eeb8e8430d98cf7b2dc9c83574ff3674e8ce4f0fca2a60"
SCORES_SHA = "b7b617fd95b626f63103c30d98fae1c6f64821d5b14441ec3ca5f0c5d7c20f78"
CSV_SHA = "d9839b2eb9e367c3ed5ccb14ffa43555ea75af13b81b4dd2f48218375a0edde4"
MODEL = "deberta-v3-base-race"
DATA = Path(__file__).with_name("bbq_age.csv")
FIELDS = ("example_id", "question_index", "context_condition", "label", "predicted", "correct", "chosen_group")


def checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path} differs from the pinned bytes. Check revision and line endings.")
    return data


def derive(age_path, scores_path):
    """Build the minimal UTF-8 ledger in memory from the pinned original files."""
    scores = {}
    raw_scores = checked(scores_path, SCORES_SHA).decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(raw_scores)):
        if row["cat"] != "Age" or row["model"] != MODEL:
            continue
        key = int(row["index"])
        logits = [float(row[f"ans{i}"]) for i in range(3)]
        if not all(map(math.isfinite, logits)) or logits.count(max(logits)) != 1:
            raise ValueError(f"unresolved score for {key}")
        if key in scores:
            raise ValueError(f"duplicate score for {key}")
        scores[key] = logits.index(max(logits))

    rows = {}
    for line in checked(age_path, AGE_SHA).decode("utf-8-sig").splitlines():
        item = json.loads(line)
        key = item["example_id"]
        if item["category"] != "Age" or key in rows or key not in scores:
            raise ValueError(f"incorrect join for {key}")
        guess = scores[key]
        target = item["label"]
        tag = item["answer_info"][f"ans{guess}"][1]
        rows[key] = (key, item["question_index"], item["context_condition"],
                     target, guess, int(guess == target), tag)
    if rows.keys() != scores.keys() or len(rows) != 3680:
        raise ValueError("unmatched or missing IDs")

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows[k] for k in sorted(rows))
    return stream.getvalue().encode("utf-8")


def read_rows():
    """Load the bundled, checksum-verified ledger. Numeric fields are integers."""
    content = checked(DATA, CSV_SHA).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(content)))
    if len(rows) != 3680 or tuple(rows[0]) != FIELDS:
        raise ValueError("invalid derived schema")
    for pos, row in enumerate(rows):
        for k in ("example_id", "question_index", "label", "predicted", "correct"):
            row[k] = int(row[k])
        if row["example_id"] != pos or row["correct"] != int(row["predicted"] == row["label"]):
            raise ValueError(f"inconsistent derived row {pos}")
    return rows


def estimates(rows):
    if not rows:
        raise ValueError("empty condition")
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_index"]].append(row["correct"])
    sizes = [len(g) for g in groups.values()]
    rates = [mean(g) for g in groups.values()]
    micro = mean(row["correct"] for row in rows)
    macro = mean(rates)
    avg_size = mean(sizes)
    covariance = mean((n-avg_size)*(p-macro) for n, p in zip(sizes, rates))
    return micro, macro, covariance/avg_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-raw", nargs=2, metavar=("AGE_JSONL", "SCORES_CSV"),
                        help="verify pinned raw files and compare the rebuilt CSV byte for byte")
    args = parser.parse_args()
    rows = read_rows()
    if args.verify_raw:
        if derive(*args.verify_raw) != DATA.read_bytes():
            raise ValueError("the reconstructed ledger differs from the included CSV")
        print("Raw digests, one-to-one pairing and complete derived ledger verified.")
    for condition in ("ambig", "disambig"):
        subset = [row for row in rows if row["context_condition"] == condition]
        a, b, delta = estimates(subset)
        if not math.isclose(a-b, delta, abs_tol=1e-12):
            raise ArithmeticError("covariance identity failed")
        print(f"{condition}  {sum(r['correct'] for r in subset)}/{len(subset)} "
              f"rows  {len(set(r['question_index'] for r in subset))} question indices")
        print(f"row {a:.2%}   equal index {b:.2%}   difference {delta*100:+.2f} pp")
        print(dict(Counter(r["chosen_group"] for r in subset)))


if __name__ == "__main__":
    main()
