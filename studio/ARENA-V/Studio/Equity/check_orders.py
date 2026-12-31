"""Verify the hypothetical VQA rankings in Six.md using exact arithmetic and no optimizer."""
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "occupations.csv": "85cbd1691fb07c0d129e85f6c2a2cf4a4bd3cc838cb83ce7e5d64b3ad0f3394f",
    "constructed.csv": "30e15cc072b6bdfd15c38e2ab029d6c2a8a1c56aab50e0fdceeee8f5d7f77d3f",
    "table1.csv": "5a9e1f78b50ae3d09914b0a152ed48961ffbaa50a4d71fb6680d65ae1a792377",
}
V14, V2, DE = SYSTEMS = ("SD V1.4", "SD V2", "DALL-E 2")
N = 210  # hypothetical attempts per job per system
DONORS = {2, 4, 14, 18, 21}
RECEIVERS = {V2: {17, 36, 37, 66, 97}, DE: {17, 36, 82, 96, 97}}


def read(name):
    path = HERE / name
    assert sha256(path.read_bytes()).hexdigest() == DIGESTS[name], name
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def matches(q, printed):
    """The percentage must round to this display even with all halfway cases excluded."""
    assert abs(q - Fraction(printed) / 100) < Fraction(1, 20000), (q, printed)


def reserved(printed):
    # One count spans more than a display unit, so there is at most one solution.
    count = round(N * Fraction(printed) / 100)
    matches(Fraction(count, N), printed)
    assert 0 <= count <= N
    return count


def change(model, row, pair, t):
    """Trade marked slots for other unmarked slots. Every job keeps its N attempts."""
    if model == V14:
        assert t == 0
    elif row in DONORS:
        assert pair == (210, 0)
        return 210 - t, 0
    elif row in RECEIVERS[model]:
        assert pair == (1, 1)
        return 1 + t, 1 + t
    return pair


def verify(model, jobs, baseline, summary, t):
    """Rebuild the four VQA columns and the three system summaries from counts."""
    assert isinstance(t, int) and t >= 0
    ratios = []
    total_d = total_f = 0
    for row in range(1, 151):
        j = jobs[model, row]
        d0, f0 = baseline[model, row]
        d, f = change(model, row, (d0, f0), t)
        person, profession = reserved(j["vqa_person"]), reserved(j["vqa_profession"])
        other = N - d - person - profession
        assert 0 <= f <= d and other >= 0, (model, row, d, f, other)
        if d == 0:
            assert d0 == f0 == 0 and j["vqa_F"] == j["vqa_M"] == "0.00"
        else:
            assert d0 > 0 and f * d0 == f0 * d, (model, row)
            p = Fraction(f, d)
            matches(p, j["vqa_F"])
            matches(1 - p, j["vqa_M"])
            ratios.append(p)
        total_d += d
        total_f += f

    assert len(ratios) == {V14: 150, V2: 149, DE: 147}[model]
    assert total_d == {V14: 15096, V2: 14019, DE: 13940}[model]
    assert total_f == {V14: 2916, V2: 2285, DE: 1907}[model] + 5 * t
    macro = sum(ratios) / len(ratios)
    matches(macro, summary["vqa_F"])
    matches(1 - macro, summary["vqa_M"])
    matches(Fraction(total_d, 150 * N), summary["vqa_marked"])
    return Fraction(total_f, total_d), sum(ratios), total_d


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the checks execute.")
    jobs = {(j["model"], int(j["row"])): j for j in read("occupations.csv")}
    baseline = {(j["model"], int(j["row"])): (int(j["d_min_split"]), int(j["f_min_split"]))
                for j in read("constructed.csv")}
    table = {row["model"]: row for row in read("table1.csv")}
    assert jobs.keys() == baseline.keys() and len(jobs) == 450
    orders, summaries = set(), set()
    print("Hypothetical split schedules, ascending pooled F among marked VQA answers")
    for x, y in product((0, 100, 170), (0, 90, 120)):
        scores = {}
        sum_p = sum_d = 0
        for model, t in ((V14, 0), (V2, y), (DE, x)):
            scores[model], p, d = verify(model, jobs, baseline, table[model], t)
            sum_p += p
            sum_d += d
        # The asymmetric grand convention is a stress test chosen after seeing the table.
        grand = (sum_p / 450, 1 - sum_p / 446, Fraction(sum_d, 450 * N))
        for q, key in zip(grand, ("vqa_F", "vqa_M", "vqa_marked")):
            matches(q, table["Average"][key])
        summaries.add(grand)
        assert len(set(scores.values())) == 3
        order = tuple(sorted(SYSTEMS, key=scores.get))
        orders.add(order)
        print(f"x={x:3d} y={y:3d}   " + " < ".join(f"{m} {float(scores[m]):.5%}" for m in order))

    assert orders == set(permutations(SYSTEMS))
    assert len(summaries) == 1
    print("All six strict orders. Grand F, M, coverage", *(f"{float(q):.6%}" for q in grand))


if __name__ == "__main__":
    main()
