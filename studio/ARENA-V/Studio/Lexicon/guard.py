"""Independent, offline checks on the frozen Lexicon receipts.

Run from this directory. The default checks the practice tape. Use --panel main
to check all 224 assignments. Optional --archive PATH checks original CIFAR-10
binary roster and pixel hashes in memory. Optional --tokenizer DIR|JSON checks
every caption against a local, pinned tokenizer and needs the tokenizers package.
Neither option runs a model. No accuracy or inclusion decision uses these checks.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import re
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG_SHA = "e480544496cd2f7db482b130c4562f9932caf8ae6b61bb5717fb94d724a22b1c"
BINARY_SHA = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
TOKENIZER_SHA = "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842"
PRACTICE_SOURCES = (
    "7cbda40c52a00fdb4343e76a94b670a6280112167d0e5a0acd9dfeb76d34cff4",
    "633ac182f33d66810d2d9122ce8e1e0790e460b0fe2a3f8bd19683bac54b65d1",
)
NAMES = "airplane automobile bird cat deer dog frog horse ship truck".split()
# Indexed by the official CIFAR class ID. Each of these ten words is one CLIP token.
NOUN = (16451, 25258, 3329, 2368, 8700, 1929, 11438, 4558, 1158, 4629)
KEEP = (0, 1, 2, 4, 6, 7, 8, 9)
SHAPES = {
    "index": ("i8", ()), "true": ("i8", ()), "rep": ("i8", ()),
    "pair": ("i8", (2,)), "source": ("U64", ()),
    "scores": ("f4", (2, 8192)), "blank": ("f8", ()),
    "direction": ("f8", (2, 128)), "projected": ("f8", (2, 768)),
    "checks": ("f8", (2, 8)), "references": ("f8", (2, 3)),
    "tokens": ("i4", (2, 4, 32)),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_file(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    require(actual == expected, f"Unexpected SHA-256 for {path.name}")


def local_tokenizer(path):
    if path.is_dir():
        path = path / "tokenizer.json"
    verify_file(path, TOKENIZER_SHA)
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def caption_rows(classes, tokenizer=None):
    """Both full prompts precede both short prompts. Padding has two layers."""
    rows = []
    for long, c in itertools.product((True, False), classes):
        article = 550 if c in (0, 1) else 320
        prefix = [320, 1125, 539] if long else []
        ids = [49406, *prefix, article, NOUN[c], 269, 49407]
        if tokenizer is not None:
            phrase = ("an " if c in (0, 1) else "a ") + NAMES[c] + "."
            if long:
                phrase = "a photo of " + phrase
            require(tokenizer.encode(phrase).ids == ids, f"Tokenizer disagrees on {phrase}")
        # The tokenizer repeats EOS to length eight. The recorder uses -1 thereafter.
        rows.append(ids + [49407] * (8 - len(ids)) + [-1] * 24)
    return np.array(rows, dtype=np.int32)


def assignment(panel):
    if panel == "practice":
        return [(6, (0, 1), 0), (9, (0, 1), 1)]
    require(panel == "main", "Unknown panel")
    return [(KEEP[i], tuple(sorted((i, j))), r)
            for i, j in itertools.permutations(range(8), 2) for r in range(4)]


def rank(index):
    return hashlib.sha256(f"studio-v5-eight|{index}".encode("ascii")).digest()


def check_roster(data, panel, tokenizer=None):
    codes = data["index"].tolist()
    sources = data["source"].tolist()
    require(len(set(codes)) == len(codes) and all(0 <= j < 10000 for j in codes),
            "Duplicate or out-of-range record index")
    require(len(set(sources)) == len(sources) and
            all(re.fullmatch("[0-9a-f]{64}", s) for s in sources), "Source hash format or duplicate")
    if panel == "practice":
        require(codes == [0, 1] and tuple(sources) == PRACTICE_SOURCES, "Wrong practice sample")
    else:
        require(set(sources).isdisjoint(PRACTICE_SOURCES), "Practice overlap")
        for start in range(0, 224, 28):
            chunk = codes[start:start+28]
            require(chunk == sorted(chunk, key=rank), "Wrong within-class rank order")

    old = caption_rows((3, 5), tokenizer)
    tables = {}
    for i, (true, pair, rep) in enumerate(assignment(panel)):
        require(data["true"][i] == true and tuple(data["pair"][i]) == pair
                and data["rep"][i] == rep, f"Assignment mismatch at row {i}")
        if pair not in tables:
            new = caption_rows(tuple(KEEP[j] for j in pair), tokenizer)
            tables[pair] = np.stack((new, old))
        require(np.array_equal(data["tokens"][i], tables[pair]), f"Prompt mismatch at row {i}")


def check_measurements(data):
    checks = data["checks"]
    require(((0 <= checks) & (checks < .002)).all(), "Forward check outside tolerance")
    # Native readout uses FP32 before storage and is promoted for this subtraction.
    observed = data["scores"][:, :, [0, 8191, 5541]].astype(float)
    require(np.array_equal(np.abs(observed - data["references"]), checks[:, :, :6:2]),
            "Saved endpoint or mixed-state discrepancy disagrees with scores")
    # Each row of the projected table must be the same linear map of its 128 inputs.
    # A left singular basis spans all possible predictions from those inputs.
    x = data["direction"].reshape(-1, 128)
    y = data["projected"].reshape(-1, 768)
    if len(x) <= x.shape[1]:
        return None  # The four practice rows do not overdetermine a 128-input map.
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    u = u[:, s > s[0] * max(x.shape) * np.finfo(float).eps]
    residual = float(np.max(np.abs(y - u @ (u.T @ y))))
    require(residual <= 1e-8 * max(1., np.abs(y).max()), "Inconsistent shared linear projection")
    return residual


def check_archive(data, panel, path):
    """Recreate indices independently. Read only the metadata and required split."""
    verify_file(path, BINARY_SHA)
    with tarfile.open(path, "r:gz") as archive:
        def payload(name):
            info = archive.getmember("cifar-10-batches-bin/" + name)
            require(info.isfile(), "Expected an ordinary binary archive member")
            with archive.extractfile(info) as f:
                return f.read()
        require(payload("batches.meta.txt").decode("ascii").split() == NAMES, "Class names")
        raw = payload("test_batch.bin" if panel == "main" else "data_batch_1.bin")
    records = np.frombuffer(raw, np.uint8).reshape(10000, 3073)
    labels = records[:, 0]
    indices = [0, 1]
    if panel == "main":
        require(np.array_equal(np.bincount(labels), np.full(10, 1000)), "Test class counts")
        ordered = sorted(range(10000), key=rank)
        indices = [j for c in KEEP for j in [i for i in ordered if labels[i] == c][:28]]
    require(np.array_equal(data["index"], indices), "Archive roster mismatch")
    require(np.array_equal(data["true"], labels[indices]), "Archive label mismatch")
    for row, index in enumerate(indices):
        pixels = records[index, 1:].reshape(3, 1024).T.tobytes()
        require(hashlib.sha256(pixels).hexdigest() == data["source"][row],
                f"Archive RGB hash mismatch at row {row}")


def verify(data, panel, *, archive=None, tokenizer=None):
    n = len(assignment(panel))
    require(set(data) == set(SHAPES) | {"config", "panel"}, "Unexpected field list")
    for key in ("panel", "config"):
        require(data[key].shape == () and data[key].dtype.kind == "U", f"{key} must be a scalar string")
    require(data["panel"].item() == panel, "Wrong panel name")
    require(hashlib.sha256(data["config"].item().encode()).hexdigest() == CONFIG_SHA,
            "Recording configuration differs from the frozen practice run")
    for key, (kind, shape) in SHAPES.items():
        a = data[key]
        require(a.shape == (n, *shape) and a.dtype == np.dtype(kind), f"Invalid {key} shape or dtype")
        if key != "source":
            require(np.isfinite(a).all(), f"Nonfinite {key}")
    check_roster(data, panel, tokenizer)
    residual = check_measurements(data)
    if archive is not None:
        check_archive(data, panel, archive)
    return residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("practice", "main"), default="practice")
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--archive", type=Path, help="Local CIFAR-10 binary tar.gz")
    parser.add_argument("--tokenizer", type=Path, help="Local pinned CLIP directory or tokenizer.json")
    args = parser.parse_args()
    tokenizer = local_tokenizer(args.tokenizer) if args.tokenizer else None
    with np.load(args.folder / (args.panel + ".npz"), allow_pickle=False) as tape:
        require(len(tape.files) == len(set(tape.files)), "Duplicate keys")
        data = dict(tape)
    error = verify(data, args.panel, archive=args.archive, tokenizer=tokenizer)
    print(f"Verified {args.panel}, {len(data['index'])} rows, both arms, pinned receipt and captions.")
    print("Source RGB hashes", "recomputed" if args.archive else "format and uniqueness only")
    print("Tokenizer", "local replay" if tokenizer else "pinned ID table")
    if error is not None:
        print(f"Maximum residual of a shared linear map {error:.3g}")
    print("These consistency checks do not rerun inference or certify all model scores.")


if __name__ == "__main__":
    main()
