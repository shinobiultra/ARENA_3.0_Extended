"""Small deterministic source generator and reader. No audio files or model runtime."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR, N = 48000, 48
CLIPS = "ABLEGR"
PROMPTS = (
    "The number of noise bursts is one.", "The number of noise bursts is two.",
    "A short burst of noise occurs once.", "A short burst of noise occurs twice.",
    "One burst of white noise.", "Two bursts of white noise.",
)
FIELDS = ("number1", "number2", "occurrence1", "occurrence2", "label1", "label2")


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source(i):
    """One generator draw. All arrays are FP32, mono. Return first half and six 10 s clips."""
    rng = np.random.Generator(np.random.PCG64([5519, i]))
    onset, duration = int(rng.integers(500, 4001)), int(rng.integers(60, 181))
    n, start = SR * duration // 1000, SR * onset // 1000
    def make_half():
        noise = rng.standard_normal(n) * np.hanning(n)
        x = np.zeros(5 * SR, dtype=np.float32)
        x[start:start+n] = noise * (.07 / np.sqrt(np.mean(noise**2)))
        return x
    x, fresh = make_half(), make_half()
    zero = np.zeros_like(x)
    a, b = np.concatenate((x, zero)), np.concatenate((x, x))
    s = np.float32(np.sqrt(2.))
    clips = dict(zip(CLIPS, (a, b, np.concatenate((zero, x)), b / s, a * s,
                            np.concatenate((x, fresh))), strict=True))
    return onset, duration, x, clips


def load(root=HERE):
    """Read certified file order. Return [source,clip,prompt,count] cosines and scalar checks."""
    root = Path(root)
    info = json.loads((root / "Run.json").read_text())
    for name in ("Scores.csv", "Readout.csv"):
        if sha(root / name) != info["files"][name]:
            raise ValueError(f"{name} has changed since extraction")
    with (root / "Scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [(int(r["source"]),r["clip"]) for r in rows] != [(i,k) for i in range(N) for k in CLIPS]:
        raise ValueError("Missing or reordered clip")
    scores = np.array([[float(r[k]) for k in FIELDS] for r in rows]).reshape(N, len(CLIPS), 3, 2)
    if not np.isfinite(scores).all() or np.max(abs(scores)) > 1+1e-6:
        raise ValueError("Invalid cosine")
    with (root / "Readout.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["source"]) for r in rows] != list(range(N)):
        raise ValueError("Missing or reordered source")
    for r in rows:
        for a,b in (("x","B"),("tail1","A"),("tail2","A"),("pad","A")):
            if r[a+"_sha"] != r[b+"_sha"] or r["A_sha"] == r["B_sha"]:
                raise ValueError("Processor replay failed")
    head = {key:np.array([float(r[key]) for r in rows])
            for key in rows[0] if not key.endswith("_sha")}
    if not all(np.isfinite(v).all() for v in head.values()):
        raise ValueError("Nonfinite readout")
    return scores, head, info
