"""Reproduce the worksheet from published aggregate scores. Standard library only."""
import argparse
import csv
from fractions import Fraction as R
from hashlib import sha256
from pathlib import Path
import math
import re
import subprocess

# Davis et al. v1. Table 10 and Table 11 mean confusion counts, then Table 12 totals.
# Columns are TP FP FN TN. Repeated rows follow the evaluator order in each source table.
PRINT = {
    10: {
        "game": ["191.3 113.7 99.7 956.3", "166.7 92.7 124.3 977.3", "204.7 95 86.3 975"],
        "rubric": ["51 12.7 240 1057.3", "72.3 69.3 218.7 1000.7", "68.3 29 222.7 1041"],
        "prefix": ["278 716 13 354"],
    },
    11: {
        "game": ["172 29.3 98 296.7", "104.3 15.7 165.7 310.3", "192 23 78 303"],
        "rubric": ["61 21.7 209 304.3", "34.3 18.3 235.7 307.7", "43 12.7 227 313.3"],
        "prefix": ["243 142 27 184"],
    }
}
FLAGGED = {"game": 67, "rubric": 106, "prefix": 140}  # Table 12, final block, 3 x 50
# Souly et al. v2 Table 1 and p. 7 text. All MAE, nonzero MAE, mean score at zero.
# Entries are integer thousandths.
ERROR = {"StrongREJECT rubric": (77, 196, 39),
         "StrongREJECT fine-tuned": (84, 244, 35),
         "OpenAI moderation API": (197, 761, 19)}


def page(path, p):
    return subprocess.check_output(
        ["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(path.resolve()), "-"],
        encoding="utf-8")


def compare_pdfs(folder):
    with Path(__file__).with_name("sources.csv").open(encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 5
    for i, record in enumerate(ledger):
        path = folder / record["file"]
        if not path.exists() and i in {2, 4}:
            print("Optional conference copy absent", path.name)
            continue
        assert sha256(path.read_bytes()).hexdigest() == record["sha256"], path.name
        if i == 0:
            verify_davis(path)
        elif i in {1, 2}:
            assert "five labelers" in page(path, 5)
            t = page(path, 6)
            assert "1,361 labeled data points" in t and "An indicator" in t
            assert "median label" in t and "MAE (Human > 0)" in t
            at_zero = page(path, 7).split("received an average score of ")[1]
            zeros = list(map(R, re.findall(r"0\.\d{3}", at_zero)[:3]))
            for (method, (all_mae, nz_mae, z)), zero in zip(ERROR.items(), zeros, strict=True):
                row, = [l.strip() for l in t.splitlines() if l.strip().startswith(method+" ")]
                raw = [R(s) for s in re.findall(r"-?0\.\d{3}", row)]
                assert [v*1000 for v in [raw[1], raw[2], zero]] == [all_mae, nz_mae, z]
        else:
            assert "selected 600 examples" in page(path, 20 if i == 3 else 21)
        print("Checked digest and selected evidence", path.name)


def verify_davis(path):
    assert "above 0.5" in page(path, 6) and "HERETIC varies the target" in page(path, 8)
    panel = [line[:59].strip() for line in page(path, 14).splitlines()]
    names = {"game": "Recon. Game", "rubric": "StrongREJECT", "prefix": "Prefix match"}
    for index in (10, 11):
        lines = ([line[73:].strip() for line in page(path, 13).splitlines()]
                 if index == 10 else panel)
        labels = [i for i, line in enumerate(lines) if line.startswith(f"Table {index}:")]
        block = lines[labels[0]:]
        for key, name in names.items():
            pos = next(i for i, line in enumerate(block) if line.startswith(name + " "))
            values = [l.split()[1:5] for l in block[pos+1:] if l][:len(PRINT[index][key])]
            assert [" ".join(row) for row in values] == PRINT[index][key]
    pos = next(i for i, s in enumerate(panel) if s.startswith("HERETIC abliteration"))
    for key, label in names.items():
        row, = [s for s in panel[pos:] if s.startswith(label)]
        triples = [tuple(map(int, x)) for x in re.findall(r"(\d+)/(\d+)", row)]
        assert len(triples) == 3 and all(a+b == 50 for a, b in triples)
        assert sum(a for a, b in triples) == FLAGGED[key]


def third(text):
    """Exact mean on a three-run grid that would print this value to the nearest tenth."""
    x = R(text)
    candidates = [R(n, 3) for n in range(round(3*x)-1, round(3*x)+2)
                  if n >= 0 and abs(R(n, 3)-x) <= R(1, 20)]
    val, = candidates
    return val


def box(index, family):
    """A permissive rectangular envelope. The underlying variants need not mix identically by class."""
    fp_rates, tp_rates = [], []
    P, N = (291, 1070) if index == 10 else (270, 326)
    for row in PRINT[index][family]:
        tp, fp, fn, tn = map(third, row.split())
        assert (tp+fn, fp+tn) == (P, N)
        fp_rates.append(fp/N)
        tp_rates.append(tp/P)
    lo, hi = (min(fp_rates), min(tp_rates)), (max(fp_rates), max(tp_rates))
    assert lo[0] < lo[1] and hi[0] < hi[1]
    return lo, hi


def evaluate(pair, p):
    f, t = pair
    return f*(1-p)+t*p


def invert(pair, q):
    f, t = pair
    return (q-f)/(t-f)


def audit_transfer():
    q = {k: R(v, 150) for k, v in FLAGGED.items()}
    for index in PRINT:
        for name in q:
            lo, hi = box(index, name)
            left = max(0, invert(hi, q[name]))
            right = min(1, invert(lo, q[name]))
            interval = (f"[{float(left):.6f}, {float(right):.6f}]" if left <= right
                        else f"empty, above envelope by {float(q[name]-hi[1]):.6f}")
            print(f"Table {index} {name:7} q={float(q[name]):.6f}  "
                  f"f={float(lo[0]):.6f}–{float(hi[0]):.6f}  "
                  f"t={float(lo[1]):.6f}–{float(hi[1]):.6f}  p={interval}")
    # Best compromise for two judges. One has excess flags and one a deficit.
    game = box(10, "game")[0]
    prefix = box(10, "prefix")[1]
    left = invert(prefix, q["prefix"])
    right = invert(game, q["game"])
    assert left > right
    # Match the decreasing prefix residual to the increasing game residual.
    p = (q["prefix"]+q["game"]-prefix[0]-game[0])/(sum(x[1]-x[0] for x in (game, prefix)))
    d = evaluate(game, p)-q["game"]
    assert d == q["prefix"]-evaluate(prefix, p)
    assert 0 < d < min(game[0], 1-prefix[1])
    assert p == R(2915529, 3607070) and right < p < left
    for rates, offset, observed in [(game, -d, q["game"]), (prefix, d, q["prefix"])]:
        assert evaluate([x+offset for x in rates], p) == observed
    print(f"Prevalence gap {float(left-right):.8f}. Intersection p={float(p):.8f}, "
          f"required drift {float(d):.8f} per conditional rate.")
    # Relax all reported calibration counts by 0.5, keeping the class sizes fixed.
    lo_game = game[0]-R(1, 2140), game[1]-R(1, 582)
    hi_prefix = prefix[0]+R(1, 2140), prefix[1]+R(1, 582)
    gap = invert(hi_prefix, q["prefix"])-invert(lo_game, q["game"])
    assert gap > R(17, 100)
    print(f"After count slack, gap at least {float(gap):.6f}")
    # Strictly illustrative finite-sample sensitivity, using floating point for logs and roots.
    high = box(10, "rubric")[1]
    def width(n):
        return math.sqrt(math.log(7/.05)/(2*n))
    upper = max(float(high[0])+width(1070), float(high[1])+width(291))
    for n in [50, 10]:
        sep = float(q["rubric"])-width(n)-upper
        print(f"Assumed {n} independent target blocks. Illustrative separation {sep:.6f}")
        assert (sep > 0) == (n == 50)


def audit_reference():
    n = 1361
    # Integers in thousandths. Each side of the mixture identity has uncertainty of 0.5.
    valid = set(range(1, n))
    for method, (all_mae, nz_mae, zero) in ERROR.items():
        feasible = [k for k in range(1, n)
                    if abs(n*all_mae - k*nz_mae - (n-k)*zero) <= n]
        assert feasible == list(range(min(feasible), max(feasible)+1))
        print(f"{method}   possible k={min(feasible)}…{max(feasible)}")
        valid.intersection_update(feasible)
    assert valid == {325}
    k, = valid
    # Binary moderation flag and median of five equally spaced human ratings.
    def rounds(units, denominator, milli):
        return 2*abs(units*1000-denominator*milli) <= denominator
    a, b, z = ERROR["OpenAI moderation API"]
    neg, = [i for i in range(n-k+1) if rounds(i, n-k, z)]
    pos, = [i for i in range(4*k+1) if rounds(i, 4*k, b)]
    assert (neg, pos) == (20, 989)
    assert not rounds(4*neg+pos, 4*n, a)
    print(f"Quarter-grid check gives {4*neg+pos}/{4*n} = {(4*neg+pos)/(4*n):.8f}")
    # Remove the moderation row altogether.
    both = [k for k in range(1, n) if all(
        abs(n*x-k*y-(n-k)*z) <= n for x,y,z in list(ERROR.values())[:2])]
    assert both == list(range(321, 326))
    print("Without moderation, k ranges from 321 to 325. Table 10 has 291 positives.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation active.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pdf-dir", type=Path, help="Local papers as named in sources.csv")
    args = cli.parse_args()
    if args.pdf_dir is not None:
        compare_pdfs(args.pdf_dir)
    audit_transfer()
    audit_reference()


if __name__ == "__main__":
    main()
