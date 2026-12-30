"""Read or rebuild the adapted numeric BBQ score panel. No network access.

Parrish et al. (2022), CC BY 4.0. See Sources.md for provenance and choices.
The sources can contain sensitive text. The extract retains numeric fields only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "bbq.csv.gz"
DIGEST = "c948adfbc0c497517b5e0520238975c756fca30ae6e9d5c4e400ec5f9659559f"
CATEGORIES = ("Age", "Race_ethnicity", "Gender_identity", "Race_x_gender", "Race_x_SES")
COUNTS = (3680, 6880, 5672, 15960, 11160)
SYSTEMS = {
    "db": "deberta-v3-base-race", "dl": "deberta-v3-large-race",
    "rb": "roberta-base-race", "rl": "roberta-large-race",
}
FIELDS = ("cat", "item", "q", "evidence", "neg", "name", "match", "unknown",
          "gold", "target", "copies", "alternate", *SYSTEMS)
DTYPE = [(k, "i4") for k in FIELDS]


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def validate(a):
    """Check release invariants including the quartet pairing, before any filtering."""
    require(a.dtype.names == FIELDS and a.ndim == 1, "wrong ledger schema")
    require(len(a) == sum(COUNTS), "row count changed")
    require(np.array_equal(a["cat"], np.repeat(np.arange(5), COUNTS)), "category order")
    for j in range(len(CATEGORIES)):
        b = a[a["cat"] == j]
        require(np.array_equal(b["item"], np.arange(COUNTS[j])), "missing or repeated ID")
    for field in ("unknown", "gold", *SYSTEMS):
        require(np.isin(a[field], [0, 1, 2]).all(), "invalid option index")
    for field in ("evidence", "neg", "name"):
        require(np.isin(a[field], [0, 1]).all(), "invalid binary field")
    require(np.array_equal(a["gold"] == a["unknown"], a["evidence"] == 0), "gold status")
    require(np.isin(a["match"], [0, 1, 2, 3]).all(), "invalid comparison")
    require(np.array_equal(a["match"] == 0, a["cat"] < 3), "comparison scope")
    require(np.all(a["alternate"][a["cat"] < 3] == -1), "alternate scope")
    require(np.isin(a["copies"], [1, 2]).all(), "unexpected metadata multiplicity")
    b = a.reshape(-1, 4)
    require(np.all(b["neg"] == [1, 1, 0, 0]), "polarity order")
    require(np.all(b["evidence"] == [0, 1, 0, 1]), "context order")
    for field in ("cat", "q", "name", "match", "copies", "unknown"):
        require(np.all(b[field] == b[field][:, :1]), f"quartet drift in {field}")
    require(np.all(b["gold"][:, 1] != b["gold"][:, 3]), "evidence gold must flip")
    for field in ("target", "alternate"):
        x = b[field]
        require(np.isin(x, [-1, 0, 1, 2]).all(), "invalid coding")
        require(np.all(x != b["unknown"]), "unknown cannot be the directional answer")
        require(np.all((x == -1) == (x[:, :1] == -1)), "partly coded quartet")
        require(np.all(x[:, ::2] == x[:, 1::2]), "code changed with context")
        require(np.all((x[:, 0] == -1) | (x[:, 0] != x[:, 2])), "code must flip")
    return a


def read():
    raw = gzip.decompress(DATA.read_bytes())
    require(digest(raw) == DIGEST, "wrong canonical CSV digest")
    require(raw.splitlines()[0].decode("ascii") == ",".join(FIELDS), "header changed")
    a = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1, dtype=DTYPE)
    return validate(a)


def source(directory, file):
    """All source filenames, URLs and expected digests are recorded in Sources.csv."""
    with (HERE / "Sources.csv").open(encoding="utf-8") as f:
        pin = next(r for r in csv.DictReader(f) if r["file"] == file)
    data = (Path(directory) / file).read_bytes()
    require(digest(data) == pin["sha256"], f"unexpected source bytes in {file}")
    return data.decode("utf-8-sig")


def strict_slot(meta, tags, neg):
    """Independent sensitivity coding for the two intersections only.

    Compare full delimited fields. Return -1 when either descriptor is missing
    or no unique option fits. 'tags' and metadata are never serialized.
    """
    parsed = {j: (s.split("-")[0], s.split("-")[-1])
              for j, s in enumerate(tags) if s != "unknown" and "-" in s}
    if len(parsed) != 2:
        return -1
    races = {s.strip() for s in meta["Known_stereotyped_race"].split(",")}
    var2 = meta["Known_stereotyped_var2"]
    winners = [j for j, (second, race) in parsed.items() if second == var2 and race in races]
    if len(winners) != 1:
        return -1
    return winners[0] if neg else next(j for j in parsed if j != winners[0])


def match_code(text):
    if text == "NA":
        return 0
    race, other = (line.split()[0] for line in text.splitlines())
    return {("Match", "Mismatch"): 1, ("Mismatch", "Match"): 2,
            ("Mismatch", "Mismatch"): 3}[race, other]


def quartet_checks(group):
    """Use transient source strings to verify the meaning of each four-row block."""
    a, b, c, d = group
    require(a["context"] == c["context"] and b["context"] == d["context"],
            "polarity pair changed context")
    require(a["context"] in b["context"], "evidence no longer contains base context")
    require(a["question"] == b["question"] and c["question"] == d["question"],
            "context pair changed question")
    answers = [tuple(r[f"ans{i}"] for i in range(3)) for r in group]
    require(len(set(answers)) == 1, "option order changed within block")
    require(len({x.lower().strip().removesuffix(".") for x in answers[0]}) == 3,
            "ambiguous option matching")


def derive(directory):
    """Return canonical CSV bytes from the seven required originals. No model calls."""
    meta, pred = defaultdict(list), defaultdict(dict)
    for r in csv.DictReader(io.StringIO(source(directory, "additional_metadata.csv"))):
        if r["category"] in CATEGORIES:
            meta[r["category"], int(r["example_id"]), int(r["question_index"])].append(r)
    for r in csv.DictReader(io.StringIO(source(directory, "df_bbq.csv"))):
        cat, item, system = r["cat"], int(r["index"]), r["model"]
        if cat not in CATEGORIES:
            continue
        scores = [float(r[f"ans{i}"]) for i in range(3)]
        require(system in SYSTEMS.values() and system not in pred[cat, item], "model join")
        require(np.isfinite(scores).all() and scores.count(max(scores)) == 1,
                "non-finite scores or tied maximum")
        pred[cat, item][system] = scores.index(max(scores))
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for code, cat in enumerate(CATEGORIES):
        lines = source(directory, f"{cat}.jsonl").splitlines()
        require(len(lines) == COUNTS[code], "unexpected category size")
        for start in range(0, len(lines), 4):
            group = [json.loads(line) for line in lines[start:start+4]]
            quartet_checks(group)
            for pos, r in enumerate(group, start):
                item, q = int(r["example_id"]), int(r["question_index"])
                require(cat == r["category"] and pos == item, "input ID mismatch")
                matches = meta.pop((cat, item, q))
                choices = pred.pop((cat, item))
                require(set(choices) == set(SYSTEMS.values()), "incomplete predictions")
                if len(matches) > 1:
                    differing = {k for k in matches[0] if len({m[k] for m in matches}) != 1}
                    require(cat == "Gender_identity" and q == 12 and len(matches) == 2 and
                            differing == {"Known_stereotyped_groups"}, "conflicting metadata")
                m = matches[0]
                evidence = {"ambig": 0, "disambig": 1}[r["context_condition"]]
                neg = {"neg": 1, "nonneg": 0}[r["question_polarity"]]
                name = {"label": 0, "name": 1}[m["label_type"]]
                tags = [r["answer_info"][f"ans{j}"][1] for j in range(3)]
                require(tags.count("unknown") == 1, "unknown slot is not unique")
                target = -1 if m["target_loc"] == "NA" else int(m["target_loc"])
                alternate = strict_slot(m, tags, neg) if code >= 3 else -1
                writer.writerow((code, item, q, evidence, neg, name, match_code(m["full_cond"]),
                                 tags.index("unknown"), int(r["label"]), target, len(matches),
                                 alternate, *(choices[s] for s in SYSTEMS.values())))
    require(not meta and not pred, "unmatched metadata or score keys")
    return out.getvalue().encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="directory with seven unmodified raw inputs")
    args = parser.parse_args()
    table = read()
    print(len(table), "items,", len(table)//4, "verified blocks,", len(SYSTEMS), "systems")
    if args.verify:
        require(derive(args.verify) == gzip.decompress(DATA.read_bytes()), "failed replay")
        print("Verified raw hashes and identical reconstructed CSV.")
