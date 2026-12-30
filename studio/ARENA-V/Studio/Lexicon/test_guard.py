"""Mutation tests for the frozen verifier. Only two practice rows are read.

A synthetic binary archive and low-rank fixture exercise all 224 assignments.
No downloaded data, weights, third-party tokenizer or genuine test tape needed.
"""
from pathlib import Path
from unittest.mock import patch
import hashlib
import io
import tarfile
import tempfile
import unittest

import numpy as np
import guard


def practice():
    with np.load(guard.HERE / "practice.npz", allow_pickle=False) as t:
        return dict(t)


def fixture(path):
    # Artificial records carry their own integer index and two channel sentinels.
    records = np.zeros((10000, 3073), dtype=np.uint8)
    records[:, 0] = np.arange(10000) % 10
    records[:, 1:3] = np.arange(10000, dtype="<u2").view(np.uint8).reshape(-1, 2)
    records[:, 1025] = 45
    records[:, 2049] = 96
    with tarfile.open(path, "w:gz", compresslevel=1) as tar:
        for name, payload in (("test_batch.bin", records.tobytes()),
                              ("batches.meta.txt", "\n".join(guard.NAMES).encode())):
            info = tarfile.TarInfo("cifar-10-batches-bin/" + name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    rows, source = [], []
    table = [0, 1, 2, 4, 6, 7, 8, 9]
    for i, label in enumerate(table):
        order = sorted(range(label, 10000, 10),
                       key=lambda t: hashlib.sha256(b"studio-v5-eight|" + str(t).encode()).hexdigest())
        it = iter(order)
        for rival in range(8):
            if rival == i:
                continue
            for repeat in range(4):
                j = next(it)
                rows.append((j, label, min(i, rival), max(i, rival), repeat))
                interleaved = bytes((j % 256, 45, 96, j // 256)) + bytes(3068)
                source.append(hashlib.sha256(interleaved).hexdigest())
    meta = np.array(rows, np.int64)
    data = {k: np.zeros((224, *size), dtype=dt) for k, (dt, size) in guard.SHAPES.items()}
    data.update(config=practice()["config"], panel=np.array("main"), index=meta[:, 0],
                true=meta[:, 1], pair=meta[:, 2:4], rep=meta[:, 4], source=np.array(source))
    old = practice()["tokens"][0, 1]
    for i, (a, b) in enumerate(data["pair"]):
        data["tokens"][i, 0] = guard.caption_rows((table[a], table[b]))
        data["tokens"][i, 1] = old

    rng = np.random.default_rng(108)
    data["direction"] = rng.normal(size=(224, 2, 128))
    data["projected"] = data["direction"] @ rng.normal(size=(128, 768))
    return data


class TestGuard(unittest.TestCase):
    def test_practice(self):
        self.assertIsNone(guard.verify(practice(), "practice"))
        self.assertEqual(list(guard.caption_rows((6, 9))[0, :8]),
                         [49406, 320, 1125, 539, 320, 11438, 269, 49407])

    def test_mutations(self):
        for name, ix, value in [
            ("tokens", (0, 0, 0, 4), 320),       # a/an
            ("tokens", (0, 1, 1, 5), 2368),      # cat for dog
            ("tokens", (0, 0, 3, 6), -1),        # premature end of EOS padding
            ("tokens", (1, 0, 2, 9), 49407),     # corrupt recorder padding
            ("scores", (0, 1, 5541), 0.),
            ("references", (0, 0, 2), 0.),
            ("checks", (1, 0, 0), .0001),        # small but inconsistent
            ("checks", (0, 1, 7), .002),         # strict boundary
            ("direction", (1, 1, 4), np.nan),
            ("index", 1, 10000), ("index", 1, -1), ("index", 1, 0),
            ("source", 1, "Q" * 64), ("true", 1, 4), ("rep", 0, 1),
        ]:
            with self.subTest(field=name, index=ix, value=value):
                d = practice()
                d[name][ix] = value
                with self.assertRaises(ValueError):
                    guard.verify(d, "practice")

        for key in ("scores", "tokens", "config", "pair"):
            with self.subTest(field=key):
                d = practice()
                d[key] = {"scores": d["scores"].astype(float), "tokens": d["tokens"].astype(np.int64),
                          "config": np.array("{}"), "pair": d["pair"][:, 0]}[key]
                with self.assertRaises(ValueError):
                    guard.verify(d, "practice")

    def test_synthetic_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.tar.gz"
            d = fixture(path)
            error = guard.verify(d, "main")
            self.assertLess(error, 1e-10)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                guard.check_archive(d, "main", path)
            # Trust this synthetic file only for a test of the record parsing path.
            with patch.object(guard, "BINARY_SHA", hashlib.sha256(path.read_bytes()).hexdigest()):
                guard.check_archive(d, "main", path)
                bad = d["source"].copy()
                bad[[3, 4]] = bad[[4, 3]]
                with self.assertRaisesRegex(ValueError, "RGB hash"):
                    guard.check_archive(dict(d, source=bad), "main", path)
            for name in ("index", "rep", "tokens", "projected", "source"):
                with self.subTest(field=name):
                    broken = d[name].copy()
                    if name == "tokens":
                        broken[:, 0] = broken[:, 0, [1, 0, 3, 2]]
                    elif name == "projected":
                        broken[178, 0, 43] += .1
                    elif name == "source":
                        broken[10] = guard.PRACTICE_SOURCES[0]
                    else:
                        broken[[8, 9]] = broken[[9, 8]]
                    with self.assertRaises(ValueError):
                        guard.verify(dict(d, **{name: broken}), "main")


if __name__ == "__main__":
    unittest.main()
