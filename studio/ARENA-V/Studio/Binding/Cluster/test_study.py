"""Synthetic fixtures to verify the analysis and fail-closed checks. No training."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import study


def record(b):
    def row(s, h, style):
        return dict(identity=s, hue=h, style=style,
                    familiar_correct=768, target_correct=64, distractor_correct=192,
                    min_margin=1., target_drop=2., background_flips=0, abs_bg_route=.1,
                    abs_bg_value=.1, abs_bg_full=.2, abs_bg_interaction=0.)
    return dict(plan=study.plan(False, b),
                meta=dict(source=study.source_id(), torch="fixture", device="cpu", gpu=None, cuda=None),
                rows=[row(s,h,style) for s,h in study.targets(False) for style in study.STYLES])


class StudyCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for b in range(study.COUNT):
            data = record(b)
            if b < 22:
                data["rows"][1]["target_correct"] = 63
                data["rows"][1]["min_margin"] = -1.
            study.filename(self.folder,b).write_text(json.dumps(data))

    def modify(self, b, fn):
        path = study.filename(self.folder, b)
        data = json.loads(path.read_text())
        fn(data)
        path.write_text(json.dumps(data))

    def stdout(self):
        text = io.StringIO()
        with redirect_stdout(text):
            study.summarize(self.folder)
        return text.getvalue()

    def test_plot(self):
        plot = self.folder/"fixture.png"
        with redirect_stdout(io.StringIO()):
            study.summarize(self.folder, plot=plot)
        self.assertTrue(plot.read_bytes().startswith(b"\x89PNG"))

    def test_exact_gate_boundary(self):
        self.assertIn("Primary criterion met", self.stdout())
        self.modify(21, lambda d: d.update(rows=record(21)["rows"]))
        self.assertIn("Inconclusive", self.stdout())

    def test_failed_controls(self):
        def damage(d):
            for r in d["rows"]:
                r["distractor_correct"] = 0
        self.modify(4, damage)
        self.assertIn("Control failed", self.stdout())

    def test_disallow_incomplete_or_duplicate_arms(self):
        self.modify(4, lambda d: d["rows"].__setitem__(1, copy.copy(d["rows"][0])))
        with self.assertRaisesRegex(ValueError, "mispaired"):
            self.stdout()
        study.filename(self.folder, 4).unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.stdout()

    def test_disallow_mixed_seeds_and_code(self):
        self.modify(4, lambda d: d["meta"].update(source="changed"))
        with self.assertRaisesRegex(ValueError, "revision"):
            self.stdout()
        self.modify(3, lambda d: d.update(plan=study.plan(True,3)))
        with self.assertRaisesRegex(ValueError, "Wrong block"):
            self.stdout()


if __name__ == "__main__":
    unittest.main()
