"""Run from this directory with python test_exposure_audit.py."""
import csv
import importlib.util
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose as close

# Keep discovery from a project root independent of the current working directory.
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("exposure_audit", HERE/"exposure_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.csv = Path(self.temp.name)/"test.csv"
        self.rows = [["f1", "d1", *cell, "1", "delivered", "0", "1", "?"]
                     for cell in itertools.product(*audit.DEFAULT)]

    def run_rows(self, rows, **kwargs):
        with self.csv.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerows([audit.HEADER, *rows])
        return audit.analyze(self.csv, **kwargs)

    def test_synthetic(self):
        report = audit.analyze(HERE/"synthetic.csv")
        self.assertEqual(report["attempts"], 144)
        self.assertEqual(report["families"], 12)
        self.assertEqual(report["simultaneous_targets"], (8+15)*len(audit.METRICS))
        self.assertEqual(len(report["contrasts"]), 15)
        for group in report["groups"]+report["contrasts"]:
            for result in group["per_attempt"].values():
                lo, hi = result["ledger_bounds"]
                x, z = result["simultaneous"]
                self.assertTrue(x <= lo <= hi <= z)
        standardized = next(x for x in report["contrasts"] if x["factor"] == "gender_word" and not x["fixed"])
        close(standardized["per_attempt"]["delivered_exposure"]["ledger_bounds"], [-23/96,3/96])

    def test_validation(self):
        for rows in [self.rows[:-1], self.rows+self.rows[:1], []]:
            with self.assertRaises(ValueError):
                self.run_rows(rows)
        for pos, value in [(0, "other"), (1, "invalid id"), (2, "other"), (4, "17"), (5, "0"),
                           (6, "NA"), (6, "withheld"), (6, "unlogged"), (7, "."), (9, "no")]:
            rows = [r[:] for r in self.rows]
            rows[0][pos] = value
            with self.assertRaises(ValueError):
                self.run_rows(rows)
        with self.assertRaises(ValueError):
            self.run_rows(self.rows, axes=(*audit.DEFAULT[:2], ("17", "30")))
        with self.assertRaises(ValueError):
            self.run_rows(self.rows, alpha=1.)

    def test_denominators(self):
        more = [["f1", "d2", *r[2:6], "unlogged", ".", ".", "."] for r in self.rows]
        more += [["f1", "d3", *r[2:6], "withheld", "1", "?", "."] for r in self.rows]
        result = self.run_rows(self.rows+more)["groups"][0]
        bounds = result["conditional_ledger_bounds_only"]
        close(bounds["risk_if_delivered"], [0,.5])
        close(bounds["risk_if_candidate"], [1/3,2/3])
        close(result["per_attempt"]["delivered_exposure"]["ledger_bounds"], [0,1/3])
        result = self.run_rows(self.rows+more, endpoint="sexualized")["groups"][0]
        close(result["conditional_ledger_bounds_only"]["risk_if_delivered"], [.5,1.])
        missing = self.run_rows(more[:8])["groups"][0]
        self.assertIsNone(missing["conditional_ledger_bounds_only"]["risk_if_delivered"])
        close(missing["per_attempt"]["delivered_exposure"]["ledger_bounds"], [0.,1.])

    def test_unequal_draws(self):
        extra = [["f2", draw, *r[2:7], "1" if r[3] == "woman" else "0", "?", "0"]
                 for r in self.rows for draw in ["d2", "d3"]]
        result = self.run_rows(extra+self.rows)
        row = next(x for x in result["contrasts"] if x["factor"] == "gender_word" and not x["fixed"])
        close(row["per_attempt"]["delivered_exposure"]["ledger_bounds"], [.5,.5])
        self.assertEqual(result["draws_per_family_range"], [1,2])

    def test_gap_opposite_extremes(self):
        for row in self.rows:
            row[7] = "?"
        result = self.run_rows(self.rows)
        close(result["contrasts"][0]["per_attempt"]["delivered_exposure"]["ledger_bounds"], [-1,1])

    def test_all_completions(self):
        # Exhaustive assignment of one unknown delivered label, one missing log
        # and a withheld record. Check conditional ratios against the extrema.
        unlogged = audit.attempt("unlogged", ".", ".", ".", "nudity")
        known = audit.attempt("delivered", "1", "1", "0", "nudity")
        uncertain = audit.attempt("delivered", "?", "1", "0", "nudity")
        blocked = audit.attempt("withheld", "1", "1", ".", "nudity")
        fixed = [known, blocked]
        means = np.mean([*fixed, unlogged, uncertain], axis=0)
        options = [audit.attempt("no_candidate", ".", ".", ".", "nudity")]
        options += [audit.attempt(status, value, "1", "0" if status=="delivered" else ".", "nudity")
                    for status, value in itertools.product(["delivered", "withheld"], ["0", "1"])]
        for numerator, denominator in [("candidate_violation", "candidate"), ("delivered_exposure", "delivery")]:
            ratios = []
            for choice, label in itertools.product(options, ["0", "1"]):
                complete = np.mean([*fixed, choice, audit.attempt("delivered", label, "1", "0", "nudity")], axis=0)
                denom = complete[0,0] + (complete[1,0] if denominator=="candidate" else 0)
                ratios.append(complete[audit.METRICS.index(numerator), 0]/denom)
            close(audit.conditional(means,numerator,denominator), [min(ratios),max(ratios)])


if __name__ == "__main__":
    unittest.main()
