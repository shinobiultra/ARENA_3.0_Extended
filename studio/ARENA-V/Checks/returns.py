"""Read-only comparison with the rendered B11 and B12 weeks at 773909ae1.
Run without arguments for the bundled tests or give the path to research_track/blocks.
A difference calls for review. This is a snapshot comparator, not a course validator.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
from copy import deepcopy
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
if not __debug__:
    raise SystemExit("Run this checker without -O.")

# Fingerprints include fields not reproduced in the two compact CSVs.
# For each ID take the six reading fields below plus the target's focus.
READING = ("title", "url", "topic", "task", "track", "year")
META = {
    "X52": "2fb0b1a8ffe8d4769fe631ab9a7356f173b6bbfbc30aaa14a60a65be2a6c4f2e",
    "X53": "33c04557dccfc3f5b214e34e54e6dac72b225b35ab9d31e6499d805e895b1705",
    "A37": "4730c8ef1ca9013e2044e3f46e0a4fd12e76b75f69eeada47c07695c3e694d40",
    "G16": "fbf03659b989acefb85714f6eb429215f5656edace88c982ba99ac5a9648209f",
    "G40": "09285d44e779f1e346fab49b5a558faa6c6a22ab1f7a9d21035a6d98b7aa8c50",
    "G46": "b59c430ccc546e99afcb34ac2115cf1239edc84c20ee3ba4923ae658541dd0b4",
    "G53": "39caf3ba2dcc9b70cf8c609c505f0734f1e380d5952530603a8af64a25374bd3",
    "A30": "2a433d69ca678d9a36ea2e8f25f33df5de2fa8b2d7b67bbc72f69a3ca79acc25",
    "A65": "d5a88f5e21d746c5ec0728945d076b149b3471456ac308eb2f3c80c8402cdb06",
    "A68": "ac8f423669de1abd342887ff3b47743fb68beb376abab6a3c1f969b25f474ef7",
    "A69": "8a7dcf05fd3fffa5c92ad52755e0497870a770d3ef003421ffe79c659f13e996",
    "A70": "5095e8ff4b6f7babfacf04b684d182399e79644245d7de93c0b82f1c419e9f4b",
    "G17": "d819ed90baf84afb73093de64e8fa3e3c2a88e39376699bfe92acf383cf42324",
    "G51": "5a0d36ebfce1d9a3e22abbf480fd46f45bb76c77f483ae41e5462f99e37713a8",
    "G55": "addf04b1c5d45c68c4bdbc9a8f2edb842a145a18b6060acff73957a2353fb1b6",
    "A50": "7bd50df43f80ce928e4349dec8bc6377524c6339ae53d4e870f887f778bde1f2",
    "G52": "f99aead4117bd329607ea6d787849daa860a87fcbca069b4d45fea7b1f422678",
    "A39": "4e872c99a9f020c5b927c934b0e151cd5406605506f7b0994456c2941b9ddad2",
    "A53": "4d364cea874efa512d23c83e04237c9a1e346d5df58adb66ff21082426c0ee03",
    "A25": "84454eb7b0076109d653465b38e85d4a22b085b85f0a802df9c5f055c262a5d1",
    "A26": "e3ad51a4557726e11ce63684b7dbd2f68b3dcac68aa96697b31ef38cf05104c4",
    "A28": "9338cccbf5b596d4b493bbb8cea89e1763e480554c7018f51bb241f83a3f58db",
    "G54": "c7e810f5cf19c1ed0b211b81761a0f0feb7d587298ad7a353accdfffd0578d27",
    "G56": "967eada87e796daa4d7b66bf5d747434cd82d44fb59260979f09b0e9d6b8f1e1",
    "A64": "80752befdfb8ee820c0f82519dcf98a0d883f40217b60f128cac3f643bd59b50",
    "G57": "851552a5b5296571845e388edece6a821ed3fce5bec5d8eb634e86b50ad6620e",
    "A66": "c325ce79b4b289a68c7221468d0071430bffd53a57529978e8bfd42fac935a5f",
    "A67": "f2e4c09e000d173d82985464778c99ccf97d5b4c4fdc56be65d5d9dca7eb1c3c",
}
MANIFEST = {
    "weeks.csv": "c5ee4b61862b4790e928b9a6de013eea67b3a6e3acc49862c4938a23b8a8de11",
    "returns.csv": "6321b26eba52e5234e8315175d55efab3362fa42abd3e2440024f9ac4e79760c",
}

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def checksum(value):
    return digest(json.dumps(value, ensure_ascii=False, separators=(",", ":")))

def require(cond, why):
    if not cond:
        raise ValueError(why)

def text(value):
    require(isinstance(value, str) and value.strip(), "Expected nonempty text")
    return " ".join(value.split())

def read(filename):
    with (ROOT / "Evidence" / filename).open(encoding="utf-8-sig", newline="") as src:
        head, *rows = csv.reader(src, strict=True)
    require(checksum(sorted([head, *rows])) == MANIFEST[filename],
            f"Reference changed in {filename}. Review before comparison.")
    return [dict(zip(head, row, strict=True)) for row in rows]

def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"Duplicate key {key!r}")
        out[key] = value
    return out

def index(rows, key):
    return unique((row[key], row) for row in rows)

def assignments(ids):
    # ['G40 G46', 'G53', 'A30'] once collapsed to the expected four IDs.
    require(isinstance(ids, list) and all(isinstance(s, str) and s.split() == [s]
            for s in ids), "Expected a list of separate assignment IDs")
    return " ".join(ids)

def number(value):
    require(type(value) is int, "Week numbers must be integers at this revision")
    return str(value)

def validate(data):
    ww, tt = data
    weeks = index(ww, "week")
    targets = index(tt, "target")
    require(set(weeks) == {f"W{k}" for k in range(51, 61)}, "Unexpected week set")
    appearances = [k for w in weeks.values() for k in w["listed_ids"].split()]
    require(len(appearances) == len(set(appearances)) == 34, "Changed assignment count or duplicate ID")
    require(set(targets) == set(META), "Local target set changed")
    require(set(appearances)-set(targets) == set("A27 G35 L2 A29 G50 L19".split()),
            "Changed set of IDs defined outside these local maps")
    require(Counter(t["mode"] for t in tt) == {"Read":14, "Skim":14}, "Reading mode totals changed")
    for r in tt:
        k = r["target"]
        a, b, c = (int(r[x]) for x in ("introduced", "r2", "r3"))
        require(51 <= a < b < c <= 60, f"{k} stage order")
        w = weeks[f"W{a}"]
        require(k in w["listed_ids"].split() and r["block"] == w["block"], f"{k} assignment mismatch")
        for field in ("recall", "contrast", "transfer", "metadata"):
            require(re.fullmatch("[a-f0-9]{64}", r[field]), f"{k} invalid {field} digest")
    for w in ww:
        require(w["focus"] in w["listed_ids"].split(), f"{w['week']} focus missing from list")
    return weeks, targets

def metadata(reading, target):
    return checksum([text(reading[k]) for k in READING] + [text(target["focus"])])

def project(blocks):
    ww, tt = [], []
    for b in ("B11", "B12"):
        with (blocks / b / "weeks.json").open(encoding="utf-8-sig") as src:
            data = json.load(src, object_pairs_hook=unique)
        for part in ("weeks", "readings", "targets"):
            require(isinstance(data[part], dict), f"{b} missing {part} map")
        require(data["readings"].keys() == data["targets"].keys(), f"{b} inconsistent local IDs")
        for name, w in data["weeks"].items():
            ww.append(dict(block=b, week=name, focus=w["focus"], listed_ids=assignments(w["assignments"])))
        for k,r in data["targets"].items():
            require(r["assignment_ids"] == [k] and r["kind"] == "source", f"{k} target identity")
            reading = data["readings"][k]
            tt.append(dict(block=b, target=k, mode=reading["mode"],
                           introduced=number(r["introduced"]), r2=number(r["r2"]), r3=number(r["r3"]),
                           recall=digest(text(r["principle"])), contrast=digest(text(r["changed_case"])),
                           transfer=digest(text(r["transfer"])), metadata=metadata(reading,r)))
    return ww, tt

def compare(a, b):
    issues = []
    for expected, found in zip(validate(a), validate(b), strict=True):
        for k in expected:
            for field in expected[k]:
                if expected[k][field] != found[k][field]:
                    issues.append((k, field))
    return sorted(issues)

def reject(fn, arg):
    try:
        fn(arg)
    except ValueError:
        return
    raise AssertionError(f"Unexpected acceptance in {fn.__name__}")

def test(ref):
    assert compare(ref, (ref[0][::-1],ref[1][::-1])) == []
    for a,b in [("G40","G46"),("G51","A50")]:
        for field in ["recall","contrast","transfer","mode","metadata"]:
            v = deepcopy(ref)
            t = index(v[1], "target")
            assert all(t[a][k] == t[b][k] for k in ("introduced","r2","r3"))
            t[a][field], t[b][field] = t[b][field], t[a][field]
            assert compare(ref,v) == sorted([(a,field),(b,field)])
    for k,lead in [("W52","G46"),("W54","G51")]:
        v = deepcopy(ref)
        index(v[0], "week")[k]["focus"] = lead
        assert compare(ref,v) == [(k,"focus")]
    for n in (0,1):
        v = deepcopy(ref)
        v[n][1] = v[n][0]
        reject(validate, v)
    reject(assignments, ["G40 G46", "G53", "A30"])
    reject(assignments, {"G40":1, "G46":2, "G53":3, "A30":4})
    reject(number, "52")
    reject(number, True)
    reject(unique, [("W52", 1),("W52", 2)])
    v = deepcopy(ref)
    index(v[1], "target")["G40"]["r2"] = "55"
    assert compare(ref,v) == [("G40", "r2")]
    print("B11–12: 34 listed IDs, 28 local targets, 84 stage texts. All 20 negative controls rejected.")

def main():
    if len(sys.argv)>2:
        raise SystemExit("Usage: python Checks/returns.py [path/to/research_track/blocks]")
    ref = read("weeks.csv"), read("returns.csv")
    for row in ref[1]:
        row["metadata"] = META[row["target"]]
    test(ref)
    if len(sys.argv)==2:
        delta = compare(ref, project(Path(sys.argv[1])))
        if delta:
            raise SystemExit("Review these differences against the draft: " + str(delta))
        print("Local projection agrees with draft manifest. Other blocks and rendering untested.")

if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as err:
        raise SystemExit(f"Comparison incomplete. Review input. {err}") from err
