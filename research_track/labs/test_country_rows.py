"""Audit the two saved country tables without loading GPT-2."""

import json
from importlib.resources import files

from research_track.labs.country_rows import GERMANY, PAIRED, read


def test_filter_and_donor_order():
    rows = read(GERMANY)
    saved = files("research_track.blocks.B01") / "results" / "W04b.json"
    germany = json.loads(saved.read_text(encoding="utf-8"))["examples"]["Germany"]
    assert len({r["country"] for r in rows}) == len(rows) == germany["tried"] == 39
    kept = [r["country"] for r in rows if r["kept"] == "1"]
    assert " ".join(kept) == (
        "France Italy Spain Russia China Japan Greece Poland Sweden Norway Denmark Turkey "
        "Hungary Portugal Finland Thailand Netherlands England Indonesia Egypt Iran Iraq "
        "Syria Lebanon Libya Ireland Scotland Wales Austria Belgium Cuba Peru Chile Pakistan "
        "Afghanistan Philippines"
    )
    assert {r["country"]: r["unedited"] for r in rows if r["kept"] == "0"} == {
        "Switzerland": "Zurich",
        "Canada": "Toronto",
        "Australia": "Sydney",
    }
    for row in rows:
        name = row["country"]
        assert (name in kept) == (row["unedited"] == row["capital"])
        assert row["recipient"] == (kept[kept.index(name) - 1] if name in kept else "")
        flags = tuple(row[arm + "_hit"] for arm in ("wine", "random", "shared", "prompt"))
        assert flags == (("0", "0", "1", "1") if name in kept else ("", "", "", ""))
    assert germany["+ the shared step"]["copied"] == len(kept) == 36


def test_first_token_pairs_and_saved_rates():
    rows = read(PAIRED)
    assert len({r["country"] for r in rows}) == len(rows) == 90
    saved = files("research_track.blocks.B11") / "results" / "W55.json"
    rates = json.loads(saved.read_text(encoding="utf-8"))["not on the list"]
    extra = rates["other countries"]
    for row in rows:
        copy = int(row["copy_id"] == row["target_id"])
        typed = int(row["typed_id"] == row["target_id"])
        assert (row["copy_hit"], row["typed_hit"]) == (str(copy), str(typed))
        assert row["copy_minus_typed"] == str(copy - typed)
    for cohort, size, hits, copy_only, typed_only, saved_rates in (
        (
            "capital",
            42,
            (33, 33),
            {"Jamaica"},
            {"Netherlands"},
            (rates["put in after"]["1"], rates["name in the prompt"]),
        ),
        (
            "others",
            48,
            (22, 24),
            {"Mexico"},
            {"Venezuela", "Albania", "Kenya"},
            (extra["put in"], extra["name in the prompt"]),
        ),
    ):
        group = [r for r in rows if r["cohort"] == cohort]
        assert len(group) == size
        assert tuple(sum(int(r[k]) for r in group) for k in ("copy_hit", "typed_hit")) == hits
        assert tuple(round(n / size, 6) for n in hits) == saved_rates
        assert {r["country"] for r in group if r["copy_minus_typed"] == "1"} == copy_only
        assert {r["country"] for r in group if r["copy_minus_typed"] == "-1"} == typed_only


def test_intersection_after_filtering():
    kept = {r["country"] for r in read(GERMANY) if r["kept"] == "1"}
    first = {r["country"]: r for r in read(PAIRED) if r["cohort"] == "capital"}
    assert kept - first.keys() == {"France", "Japan", "Italy"}
    common = kept & first.keys()
    assert len(common) == 33
    assert sum(int(first[c]["copy_hit"]) for c in common) == 27
    assert sum(int(first[c]["typed_hit"]) for c in common) == 28
