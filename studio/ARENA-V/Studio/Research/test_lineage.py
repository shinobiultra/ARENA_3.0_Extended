"""Audit the recorded photo identities. Run python Research/test_lineage.py from Studio.

Read roster columns only, including the Placement identity fields. JPEGs, model weights
and outcome scores are unnecessary. Distinct file digests cannot establish distinct
animals, photographers, breeds or pretraining histories.
"""
import csv
from collections import Counter, namedtuple
from hashlib import sha256
from pathlib import Path

import numpy as np

STUDIO = Path(__file__).resolve().parents[1]
Photo = namedtuple("Photo", "id digest breed label rank")


def check(ok, claim):
    if not ok:
        raise AssertionError(claim)


def archive(root, folder, panel):
    with np.load(root / folder / f"{panel}.npz", allow_pickle=False) as data:
        check(data["panel"].item() == panel, f"{folder} panel name")
        cols = (data[key].tolist() for key in ("id", "source", "breed", "label", "rank"))
        return [Photo(*r) for r in zip(*cols, strict=True)]


def roster(path, panels):
    result = {key: [] for key in panels}
    with path.open(encoding="utf-8", newline="") as src:
        for r in csv.DictReader(src):
            result[r["panel"]].append(Photo(r["id"], r["sha256"], int(r["breed"]),
                                             int(r["label"]), int(r["rank"])))
    return result


def salted(salt, key):
    return sha256((salt + "|" + key).encode()).digest()


def audit(root):
    primary = archive(root, "Transfer", "primary")
    extension = archive(root, "Transfer", "extension")
    check(archive(root,"Pets","extension")==extension, "Pets extension alignment")
    for folder in ("Pets", "Order"):
        check(archive(root, folder, "primary") == primary, f"{folder} primary alignment")
    with np.load(root / "Pets/primary.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["intervention"], [r.rank < 8 for r in primary])
    with np.load(root / "Crossed/heads.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["primary_ids"], [r.id for r in primary])
    with np.load(root / "Crossed/extension.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["id"], [r.id for r in extension])
        np.testing.assert_array_equal(data["source"], [r.digest for r in extension])

    choices = roster(root / "Coalitions/assigned.csv", ("fit", "hold"))
    planned = roster(root / "Placement/roster.csv", ("smoke", "main"))
    for group in ("smoke","main"):
        with np.load(root/"Placement"/(group+".npz"),allow_pickle=False) as t:
            rows=planned[group]
            for key,attr in [("id","id"),("sha256","digest"),("breed","breed"),("rank","rank")]:
                np.testing.assert_array_equal(t[key],[getattr(p,attr) for p in rows])
            np.testing.assert_array_equal(t["y"],[1-2*p.label for p in rows])
    for name in ("fit", "hold", "smoke"):
        rows = choices[name] if name != "smoke" else planned[name]
        check(archive(root, "Coalitions", name) == rows, f"{name} archive alignment")

    # Count each reused panel once. A renamed byte-identical file is still a collision.
    groups = [primary, extension, choices["fit"], choices["hold"], planned["main"], planned["smoke"]]
    np.testing.assert_equal(list(map(len, groups)), [592, 3077, 74, 148, 2368, 2])
    photos = [p for group in groups for p in group]
    for key in ("id", "digest"):
        duplicates = [s for s, n in Counter(getattr(p, key) for p in photos).items() if n > 1]
        check(not duplicates, f"Repeated {key} across distinct assignments {duplicates[:3]}")
    for p in photos:
        check(len(p.digest) == 64 and bytes.fromhex(p.digest).hex() == p.digest, p.id)
        check(p.label == int(p.id[0].islower()) and 1 <= p.breed <= 37, p.id)
    check(len({(p.breed, p.label) for p in photos}) == 37, "Inconsistent species within breed")

    # Freeze assignments without depending on NPZ compression, timestamps or CSV row order.
    lines = [f"{i} {p.id} {p.digest} {p.breed} {p.label} {p.rank}\n"
             for i, group in enumerate(groups) for p in sorted(group)]
    check(sha256("".join(lines).encode()).hexdigest() ==
          "a71cbd98f3bcd246a8ebd1cee1d5e61ed2655cfecd892a7d7d7d014737b0fd23",
          "Assignment digest changed")

    # Ranks restart for Placement. Within a breed the 64 new files follow six Coalitions files.
    split = [[], [], []]
    for breed in range(1, 38):
        def ordered(rows):
            return sorted((p for p in rows if p.breed == breed),
                          key=lambda p: salted("arena-v5-20261229", p.id))
        test = ordered(primary + extension)
        check([p.rank for p in test] == list(range(len(test))), f"Test ranks for breed {breed}")
        check(test[:16] == ordered(primary), f"Primary assignment for breed {breed}")
        fit, hold, main = map(ordered, groups[2:5])
        check([p.rank for p in fit] == [0, 1] and [p.rank for p in hold] == [2, 3, 4, 5],
              f"Coalitions ranks for breed {breed}")
        check([p.rank for p in main] == list(range(64)), f"Placement ranks for breed {breed}")
        check(ordered(fit + hold + main) == fit + hold + main, f"Trainval order for breed {breed}")

        # Rebuild VisualSAE's split independently. Erasure and Refusal controls reuse this split.
        rows = sorted(test[16:], key=lambda p: salted("arena-studio-sae-v1", p.digest))
        for bucket, part in zip(split, (rows[:48], rows[48:60], rows[60:]), strict=True):
            check(len(part) > 0, f"Empty extension partition for breed {breed}")
            bucket.extend(part)
    counts = [[sum(p.label == y for p in group) for y in (0, 1)] for group in split]
    np.testing.assert_equal(counts, [[576, 1200], [144, 300], [271, 586]])
    print("Matching primary 592, including 296 photos assigned swaps. Matching extension 3077.")
    print("VisualSAE / Erasure / Controls fit, calibration, evaluation", list(map(len, split)))
    print("Coalitions fit 74, hold 148. Placement main 2368. Same two smoke photos excluded.")
    print("Unique non-practice photos across these assignments", len(photos) - 2)


def test_lineage():
    audit(STUDIO)


if __name__ == "__main__":
    test_lineage()
