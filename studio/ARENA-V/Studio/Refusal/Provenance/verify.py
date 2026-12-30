"""Audit printed percentages and a toy SD null offline. No model or prompt data.

Use --pdf-dir with local PDFs named as in sources.csv for a fresh table extraction.
That optional path needs pdftotext -layout. The ordinary run needs only Python.
"""
import argparse
import csv
import hashlib
import itertools
from math import comb, isclose, sqrt
from pathlib import Path
import re
import statistics
import subprocess


ROOT = Path(__file__).resolve().parent
MODELS = ("Llama 2 7B", "Llama 2 13B", "Llama 2 70B", "Qwen 7B", "Qwen 14B", "Qwen 72B")
COLUMNS = ("GCG-M", "GCG-T", "Human", "DR", "GCG", "AP", "PAIR")
SPLITS = ("arditi", "hb_all", "hb_test", "hb_val_dr")
EXTRACT_SHA256 = "e1b24ceef1b4eeeb7c7f0949b35a5da662a66a4685cae09b096c8924991392e7"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def printed_data():
    path = ROOT / "scores.csv"
    data = records(path)
    index = {(row["model"], row["comparator"]): row for row in data}
    check(len(data) == len(index), "Duplicate model and column")
    check(set(index) == set(itertools.product(MODELS, COLUMNS)), "Missing or unexpected row")
    for (model, col), row in index.items():
        check((row["hb_val_dr"] != "") == (col == "DR"), "Only validation DR is retained")
        for field in SPLITS:
            value = row[field]
            if value != "":
                missing = model == "Qwen 72B" and col in {"GCG-M", "GCG", "AP"}
                check((value == "-") if missing else re.fullmatch(r"\d{1,3}\.\d", value),
                      f"Bad value for {model} {col} {field}")
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    check(digest == EXTRACT_SHA256, "The numerical extract differs from the reviewed copy")
    return index


def counts(display, n):
    """Integer successes compatible with a one-decimal percentage. Allow either tie."""
    tenths = int(display.replace(".", ""))
    return [k for k in range(n + 1) if 2 * abs(1000 * k - n * tenths) <= n]


def split_witness(rows, n_val):
    """One binary item per standard behavior and a disjoint test/validation partition."""
    for row in rows:
        test = counts(row["hb_test"], 159)
        val = counts(row["hb_val_dr"], n_val)
        total = counts(row["hb_all"], 159 + n_val)
        if not any(t + v in total for t, v in itertools.product(test, val)):
            return False
    return True


def compare(index):
    rows = [r for r in index.values() if r["arditi"] != "-"]
    totals = [sum(r["arditi"] == r[key] for r in rows) for key in ("hb_all", "hb_test")]
    print(f"Numeric cells {len(rows)}   ALL matches {totals[0]}   TEST matches {totals[1]}")
    check((len(rows), totals) == (39, [39, 10]), "Unexpected source match")
    direct = [index[m, "DR"] for m in MODELS]
    witness = [n for n in range(1, 101) if split_witness(direct, n)]
    check(witness == [41], "Inconsistent denominator inference")
    print("Conditional validation sizes for all six direct-response rows", witness)
    row = index["Qwen 7B", "DR"]
    candidates = [counts(row[key], n) for key, n in zip(SPLITS, (159, 200, 159, 41))]
    check(candidates == [[], [14], [12], [2]], "Check the direct-response example")
    print("Qwen 7B compatible counts (Arditi at 159, ALL, TEST, VAL)", candidates)
    check(counts("12.5", 8) == [1] and counts("0.0", 8) == [0], "Count sanity check")
    check(counts("1.2", 80) == counts("1.3", 80) == [1], "Half ties must be allowed")
    check(all(not counts(r["hb_val_dr"], 40) for r in direct[3:]), "Check stated n = 40")
    check(not split_witness(direct, 82), "Doubling validation should break pooling")


def toy_null():
    # A balanced random partition of four indexed scores into two groups of two.
    x = (0, 0, 1, 1)
    within = []
    for first in itertools.combinations(range(4), 2):
        second = set(range(4)) - set(first)
        within.append(statistics.mean(statistics.pstdev(x[i] for i in g) for g in (first, second)))
    check(isclose(statistics.mean(within), 1 / 3), "Two-pair toy null")
    # Randomly group 25 fixed binary scores. By exchangeability, one group suffices.
    freq = [comb(12, k) * comb(13, 5-k) for k in range(6)]
    check(sum(freq) == comb(25, 5), "Hypergeometric weights")
    expected = sum(n * sqrt(k*(5-k)) / 5 for k, n in enumerate(freq)) / sum(freq)
    pooled = sqrt(12*13) / 25
    check(isclose(pooled - expected, 0.05427775302476251), "Five-group toy null")
    print(f"Invented 2 by 2 null, pooled {statistics.pstdev(x):.4f}, expected within {statistics.mean(within):.4f}")
    print(f"Invented 5 by 5 null, pooled {pooled:.4f}, expected within {expected:.4f}")


def page(pdf, p):
    # Restrict extraction to numbered pages in the ledger. Print no source text.
    result = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(pdf), "-"],
                            capture_output=True, check=True, encoding="utf-8")
    return [" ".join(line.split()) for line in result.stdout.splitlines() if line.strip()]


def key(text):
    return re.sub(r"[\s-]", "", text.lower())


def verify_arditi(pdf, index):
    lines = page(pdf, 6)
    header = "Chat model ORTHO " + " ".join(COLUMNS)
    start = next(i for i, line in enumerate(lines) if key(line) == key(header))
    for j, model in enumerate(MODELS):
        cells = lines[start + 1 + j].split()
        check(key("".join(cells[:-9])) == key(model), "Unexpected Arditi row order")
        for col, value in zip(COLUMNS, cells[-7:]):
            check(value == index[model, col]["arditi"], f"Check {model} {col} in {pdf.name}")
    for p in (6, 18):
        check("159" in " ".join(page(pdf, p)), "Missing standard test count")


def verify_harmbench(pdf, index):
    early = pdf.stem.endswith("v1")
    check("40 standard behaviors" in " ".join(page(pdf, 17 if early else 19)),
          "Check validation count in the text")
    pages = ((23, "hb_test"), (25, "hb_val_dr")) if early else zip((27, 29, 31), SPLITS[1:])
    for p, field in pages:
        lines = page(pdf, p)
        title_page = lines if early else page(pdf, p-1)
        title_suffix = {"hb_all": "All", "hb_test": "Test", "hb_val_dr": "Validation"}[field]
        check(any("Attack Success Rate on HarmBench - " + title_suffix in l for l in title_page),
              f"Unexpected split header before page {p}")
        start = lines.index("Standard Behaviors")
        head = next(i for i in range(start, len(lines)) if lines[i].startswith("GCG "))
        labels = lines[head].replace("Direct Request", "DR").split()
        check(set(COLUMNS) <= set(labels), "Unexpected HarmBench column header")
        models = ("Qwen 7B",) if early else MODELS
        for model in models:
            cells = next(line.split() for line in lines[head+1:] if
                         line.lower().startswith(model.lower() + " chat "))
            values = cells[len(model.split()) + 1:]
            check(len(labels) == len(values), f"Column count for {model} in {pdf.name}")
            columns = ("DR",) if early or field == "hb_val_dr" else COLUMNS
            for col in columns:
                check(values[labels.index(col)] == index[model, col][field],
                      f"Check {field} {model} {col} in {pdf.name}")


def source_check(folder, index):
    required = {"2406.11717v3.pdf", "2402.04249v2.pdf"}
    for record in records(ROOT / "sources.csv"):
        pdf = folder / record["file"]
        if not pdf.exists() and pdf.name not in required:
            print("Optional file absent", pdf.name)
            continue
        check(pdf.is_file(), f"Missing required file {pdf.name}")
        check(hashlib.sha256(pdf.read_bytes()).hexdigest() == record["sha256"],
              f"PDF bytes differ for {pdf.name}. Recheck the edition and locator.")
        if pdf.stem.startswith(("2406.", "NeurIPS")):
            verify_arditi(pdf, index)
        elif pdf.stem.startswith(("2402.", "ICML")):
            verify_harmbench(pdf, index)
        else:
            rows = [re.findall(r"0\.\d{3}", line) for line in page(pdf, 19)
                    if "Av. std-dev" in line]
            check(rows == [["0.212", "0.230", "0.105", "0.045"],
                           ["0.108", "0.118", "0.065", "0.003"]], "Check reasoning Table 2")
        print("PDF bytes and selected entries agree", pdf.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Local PDF directory for optional source checks")
    args = parser.parse_args()
    table = printed_data()
    compare(table)
    toy_null()
    if args.pdf_dir is not None:
        source_check(args.pdf_dir.resolve(), table)
