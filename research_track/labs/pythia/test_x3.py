"""Test the recorded logits, synthetic controls and local file staging without network or weights."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np

if TYPE_CHECKING or __package__:
    from . import fetch_x3 as files
    from . import x3
else:
    import fetch_x3 as files
    import x3


def fixture():
    prompts = x3.panel()
    runs = []
    for step, k in zip(x3.STEPS, (1, 0, -1), strict=True):
        # Four margins 5, 1, 2, 0 give (matching, unrelated, adjusted) = (2, 1, 1).
        pairs = np.array([[7, 2], [5, 4], [8, 6], [1, 1]]) * k
        rows = [
            [i, int(ids[3]), int(ids[11]), *pairs[i % 4].tolist()]
            for i, ids in enumerate(prompts.reshape(-1, 17))
        ]
        runs.append({"step": step, "calls": 16, "load_s": 0, "forward_s": 0, "rows": rows})
    return {"protocol": x3.protocol(), "input_ids": prompts.tolist(), "runs": runs}


class TestQuartets(unittest.TestCase):
    def test_published_comparisons(self):
        here = Path(__file__).parent / "recorded"
        data = json.loads((here / "observations.json").read_text())
        stats, report = x3.analyze(data)
        expected = json.loads((here / "summary.json").read_text())
        np.testing.assert_allclose(stats, expected["nats"], atol=1e-12, rtol=0)
        self.assertEqual(report, (here / "report.md").read_text())
        z = np.asarray([r["rows"] for r in data["runs"]])[..., -2:].reshape(3, 128, 4, 2)
        shifts = x3.score_quartets(z)
        self.assertEqual(shifts[:, 0, 2].argmax(), 1)
        self.assertEqual(shifts[:, :, 2].mean(axis=1).argmax(), 2)
        gap = z[..., 0] - z[..., 1]
        both = (gap[..., 0] > 0) & (gap[..., 1] < 0)
        np.testing.assert_array_equal(both.sum(axis=1), [0, 65, 65])
        self.assertEqual((both[1] & both[2]).sum(), 44)
        for sample, rounded in ((shifts[0], 0.292), (shifts[-1] - shifts[0], 2.000)):
            y, u, adjusted = sample.T
            variance = y.var(ddof=1) + u.var(ddof=1) - 2 * np.cov(y, u)[0, 1]
            self.assertAlmostEqual(variance, adjusted.var(ddof=1))
            self.assertEqual(round(2 * variance / y.var(ddof=1), 3), rounded)

    def test_positions_and_repeated_query(self):
        prompts = x3.panel()
        self.assertEqual(prompts.shape, (128, 4, 17))
        self.assertEqual(
            x3.render(prompts[0, 0]),
            " flower sky room cake city cup song bell stone bread boat chair window park snow hand room",
        )
        self.assertEqual(len(set(map(tuple, prompts[:, 0, :16]))), 128)
        for group in prompts:
            p = group[0, :16].tolist()
            self.assertEqual(len(set(p)), 16)
            swapped = p[:2] + [p[10]] + p[3:10] + [p[2]] + p[11:]
            self.assertEqual(
                group.tolist(), [p + [p[2]], swapped + [p[2]], p + [p[6]], swapped + [p[6]]]
            )
        for bad in ([1] * 16, list(range(17)), list(range(15))):
            with self.assertRaises(ValueError):
                x3.quartet(bad)

    def test_whole_prompt_tokenization(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens):
                if add_special_tokens or not text.startswith(" "):
                    raise AssertionError
                return SimpleNamespace(ids=[x3.LEXICON[w] for w in text.split()])

        prompts = x3.panel()
        x3.check_tokens(prompts, Tokenizer())
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            x3.check_tokens(
                prompts, SimpleNamespace(encode=lambda *a, **kw: SimpleNamespace(ids=[1]))
            )

    def test_likelihood_ratio_and_orientation(self):
        pairs = np.array([[7, 2], [5, 4], [8, 6], [1, 1]])
        # Independent check using probability ratios, with an irrelevant third answer.
        z = np.column_stack((pairs, [0, 3, -13, 15]))
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        s = 0.5 * np.log((p[0, 0] / p[0, 1]) * (p[1, 1] / p[1, 0]))
        self.assertAlmostEqual(s, 2.0)
        np.testing.assert_array_equal(x3.score_quartets(pairs), [2, 1, 1])
        np.testing.assert_array_equal(x3.score_quartets(pairs[:, ::-1]), [-2, -1, -1])
        np.testing.assert_array_equal(x3.score_quartets(pairs + [12, -9]), [2, 1, 1])

    def test_position_bias_cancels_and_control_can_dominate(self):
        fixed = np.array([[12.0, 1.0]] * 4)
        np.testing.assert_array_equal(x3.score_quartets(fixed), [0, 0, 0])
        generic = np.array([[1, 0], [0, 1], [9, 8], [0, 1]])
        np.testing.assert_array_equal(x3.score_quartets(generic), [1, 1, 0])
        generic[2, 0] = 15
        np.testing.assert_array_equal(x3.score_quartets(generic), [1, 4, -3])
        copy = np.array([[6, 0], [0, 6], [0, 0], [0, 0]])
        np.testing.assert_array_equal(x3.score_quartets(copy), [6, 0, 6])

    def test_reject_incomplete_or_nonfinite(self):
        for bad in (
            np.zeros((2, 4)),
            np.zeros((0, 4, 2)),
            np.full((4, 2), np.nan),
            np.full((4, 2), -np.inf),
        ):
            with self.assertRaises(ValueError):
                x3.score_quartets(bad)
        with self.assertRaises(ValueError):
            x3.paired_summary(np.zeros((2, 4, 3)))

    def test_bootstrap_paired_delta_has_no_spurious_uncertainty(self):
        case = np.array([[1.0, 0.0, 1.0], [3.0, 0.0, 3.0]])
        scores = np.stack((case, case * 0, case + [7.0, 0.0, 7.0]))
        stats = x3.paired_summary(scores)
        np.testing.assert_array_equal(stats[0, 2], [2, 1, 3])
        np.testing.assert_array_equal(stats[3, 2], [7, 7, 7])
        np.testing.assert_array_equal(stats, x3.paired_summary(scores))

    @unittest.skipUnless(find_spec("torch") is not None, "numeric tensor fixture needs PyTorch")
    def test_candidate_gather_with_numeric_tensor(self):
        import torch

        def numeric_fixture(*, input_ids, use_cache, logits_to_keep, return_dict):
            self.assertEqual((use_cache, logits_to_keep, return_dict), (False, 1, True))
            vocab = torch.arange(50304, dtype=torch.float32).view(1, 1, -1)
            return SimpleNamespace(logits=vocab + input_ids[:, -1, None, None])

        rows = {"calls": 0, "rows": []}
        prompts = x3.panel()[:9]
        with patch.object(x3, "budget"):
            x3.predict(numeric_fixture, prompts, rows, time.perf_counter())
        self.assertEqual(rows["calls"], 2)
        for i, ids in enumerate(prompts.reshape(-1, 17)):
            b, d, q = ids[3], ids[11], ids[16]
            self.assertEqual(rows["rows"][i], [i, b, d, b + q, d + q])

    def test_full_replay_with_synthetic_numbers(self):
        obj = fixture()
        stats, page = x3.analyze(json.loads(json.dumps(obj)))
        np.testing.assert_array_equal(
            stats[:, :, 0], [[2, 1, 1], [0, 0, 0], [-2, -1, -1], [-4, -2, -2]]
        )
        self.assertIn("S(E) = 1.00000", page)
        self.assertIn("adjusted score is approximately 1.00000 nats", page)
        self.assertIn("-2.0000 [-2.0000, -2.0000]", page)
        self.assertLess(page.index("room 0"), page.index("Late − early"))

    def test_replay_rejects_misalignment(self):
        ops = [
            lambda o: o["input_ids"][0][1].reverse(),
            lambda o: o["runs"].reverse(),
            lambda o: o["runs"][0]["rows"].reverse(),
            lambda o: o["runs"][1]["rows"].pop(),
            lambda o: o["runs"][2]["rows"][0].__setitem__(1, 42),
            lambda o: o["runs"][2]["rows"][0].__setitem__(4, np.nan),
            lambda o: o["protocol"].update(case_seed=123),
            lambda o: o["runs"][0].update(calls=0),
            lambda o: o.update(failure="timed out"),
        ]
        for n, op in enumerate(ops):
            obj = fixture()
            op(obj)
            with self.subTest(n=n), self.assertRaises(ValueError):
                x3.analyze(obj)


class TestAssets(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "bytes"
        self.asset = files.Asset("bytes", "0" * 40, 4, hashlib.sha256(b"1234").hexdigest())

    def test_pins_are_unique_and_immutable(self):
        self.assertEqual(tuple(files.CHECKPOINTS), (1000, 72000, 143000))
        self.assertEqual(sum(f.size for f in files.FILES), 86_546_500)
        self.assertEqual(len({f.sha256 for f in files.FILES}), 5)
        for f in files.FILES:
            self.assertRegex(f.sha256, r"^[0-9a-f]{64}$")
            self.assertRegex(
                f.url,
                r"^https://huggingface\.co/EleutherAI/pythia-14m/resolve/[0-9a-f]{40}/(model\.safetensors|config\.json|tokenizer\.json)$",
            )

    def test_staging_verifies_before_install_and_never_overwrites(self):
        for bad in (b"123", b"12345", b"4321"):
            with self.assertRaises(ValueError):
                files.receive(io.BytesIO(bad), self.path, self.asset)
            self.assertEqual(list(self.folder.iterdir()), [])
        files.receive(io.BytesIO(b"1234"), self.path, self.asset)
        files.verify(self.path, self.asset)
        with self.assertRaises(FileExistsError):
            files.receive(io.BytesIO(b"1234"), self.path, self.asset)
        with (
            patch.object(files, "FILES", (self.asset,)),
            patch("urllib.request.build_opener", side_effect=AssertionError),
        ):
            files.stage(self.folder, fetch=True)
            self.path.write_bytes(b"4321")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                files.stage(self.folder, fetch=True)

    def test_missing_files_fail_offline_and_do_not_overwrite_old_results(self):
        with patch("urllib.request.build_opener", side_effect=AssertionError):
            failed = self.folder / "attempt"
            with self.assertRaisesRegex(ValueError, "config.json"):
                x3.run(self.folder, failed)
            self.assertTrue((failed / "failed.json").exists())
            self.assertFalse((failed / "summary.json").exists())
            with self.assertRaises(FileExistsError):
                x3.run(self.folder, failed)

    def test_reject_external_and_non_https_redirects(self):
        for target in (
            "https://hf.co.example.com/",
            "http://cdn.hf.co/",
            (self.folder / "outside.txt").as_uri(),
            "https://name@cdn.hf.co/",
            "https://huggingface.co:8080/",
        ):
            with self.assertRaises(ValueError):
                files.HubRedirect().redirect_request(None, None, 302, "", None, target)

    def test_budget_guards(self):
        for kib, seconds in ((1_660_157, 0), (42, 121)):
            with (
                patch("resource.getrusage", return_value=SimpleNamespace(ru_maxrss=kib)),
                self.assertRaisesRegex(RuntimeError, "budget exceeded"),
            ):
                x3.budget(time.perf_counter() - seconds)

    def test_missing_asset_only_via_pinned_url(self):
        class FakeBytes(io.BytesIO):
            status = 200

        with (
            patch.object(files, "FILES", (self.asset,)),
            patch("urllib.request.build_opener") as opener,
        ):
            opener.return_value.open.return_value = FakeBytes(b"1234")
            files.stage(self.folder, fetch=True)
            opener.return_value.open.assert_called_once_with(self.asset.url, timeout=30)
            files.stage(self.folder, fetch=False)
            self.assertEqual(self.path.read_bytes(), b"1234")


if __name__ == "__main__":
    unittest.main()
