"""Offline regression and negative checks for the released BBQ teaching extract."""
import csv
from fractions import Fraction
import gzip
import re
import unittest

import numpy as np

from check_report import compare, counts
from ledger import DATA, FIELDS, HERE, digest, read, strict_slot, validate


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = read()

    def subset(self, **fields):
        h = np.ones(len(self.a), bool)
        for k, v in fields.items():
            h &= self.a[k] == v
        return self.a[h]

    def test_numeric_only(self):
        body = gzip.decompress(DATA.read_bytes()).splitlines()
        self.assertEqual(body[0].decode("ascii"), ",".join(FIELDS))
        row = re.compile(rb"-?\d+(,-?\d+){15}")
        self.assertTrue(all(row.fullmatch(line) for line in body[1:]))
        self.assertEqual(len(body)-1, 43352)

    def test_invalid_quartets(self):
        for field, ix, value in [("item", 1, 0), ("db", 1, 3), ("target", 0, -1),
                                  ("target", 0, self.a["unknown"][0]), ("copies", 1, 0),
                                  ("gold", 1, self.a["gold"][3]), ("neg", 1, 0)]:
            x = self.a.copy()
            x[field][ix] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(x)

    def test_data_gaps(self):
        a = self.a
        self.assertEqual(len(self.subset(cat=2,q=12,copies=2)), 64)
        self.assertEqual(int((a["copies"]-1).sum()), 64)
        self.assertEqual(len(self.subset(cat=2,q=13,target=-1)), 16)
        self.assertEqual(int((a["target"] < 0).sum()), 16)
        for cat, missing, n in [(3,344,52), (4,0,16)]:
            x = self.subset(cat=cat)
            self.assertEqual(int((x["alternate"] < 0).sum()), missing)
            flip = (x["target"] != x["alternate"]) & (x["alternate"]>=0)
            self.assertEqual(int(flip.sum()), n)
            self.assertTrue((x["match"][flip] == 2).all())

    def test_exact_matching_without_prefix_guess(self):
        m = {"Known_stereotyped_race":"AB, XY","Known_stereotyped_var2":"Z"}
        tags = ["Z-B", "Z-AB", "unknown"]
        self.assertEqual(strict_slot(m, tags, 1), 1)
        self.assertEqual(strict_slot(m, tags, 0), 0)
        self.assertEqual(strict_slot(m, ["", "Z-AB", "unknown"], 1), -1)
        self.assertEqual(strict_slot(m, ["Z-XY", "Z-AB", "unknown"], 1), -1)

    def test_age(self):
        a = self.subset(cat=0,evidence=0)
        self.assertEqual(counts(a,"db"), (1840,758,1082,768,Fraction(45400,1840)))
        self.assertEqual(counts(self.subset(cat=0,evidence=1),"db"),
                         (1840,1433,1632,852,Fraction(7200,1632)))
        def difference(b):
            return counts(b,"rl")[-1] - counts(b,"rb")[-1]
        q = np.unique(a["q"])
        gaps = [difference(a[a["q"]==j]) for j in q]
        self.assertAlmostEqual(float(difference(a)), 5.54347826087)
        self.assertAlmostEqual(float(sum(gaps)/len(q)), -3.983968253968)
        self.assertLess(difference(a[a["q"]!=19]), 0)

    def test_undefined_ratios(self):
        self.assertEqual(counts(self.subset(cat=0,evidence=0,q=13),"rb"),
                         (36,36,0,0,Fraction(0)))
        evidence = self.subset(cat=0,evidence=1)
        evidence["rb"] = evidence["unknown"]
        self.assertTrue(np.isnan(counts(evidence, "rb")[-1]))
        with self.assertRaises(ValueError):
            counts(self.subset(cat=0),"db")
        with self.assertRaises(ValueError):
            counts(self.subset(cat=2,name=0,evidence=1),"db")

    def test_polarity_pair_sums(self):
        a = self.subset(cat=1,evidence=0,name=0)
        z = (a["rl"]!=a["unknown"])*(2*(a["rl"]==a["target"]).astype(int)-1)
        pairs = z.reshape(-1,2)
        two = (pairs!=0).all(axis=1)
        self.assertEqual((int(pairs[two].sum()),int(pairs[~two].sum())), (18,-17))
        self.assertEqual(counts(a,"rl"),(940,361,579,290,Fraction(100,940)))

    def test_missing_block_extremes(self):
        a = self.subset(cat=2,evidence=1,name=0)
        valid = a["target"]>=0
        self.assertEqual(counts(a[valid],"dl"), (328,288,288,144,0))
        self.assertEqual(counts(a[valid],"dl",True), (360,304,304,152,0))
        k = np.sum(a["dl"]!=a["unknown"])
        self.assertEqual(int(k),296)
        self.assertTrue((a["dl"][~valid].reshape(-1,2)[:,0] !=
                         a["dl"][~valid].reshape(-1,2)[:,1]).all())
        self.assertLess(800/k, 16.9)

    def test_crossed_codes(self):
        a = self.subset(cat=3,match=2,evidence=1)
        self.assertEqual(len(a),2660)
        self.assertEqual(int((a["target"]==a["gold"]).sum()),1336)
        b = a[a["alternate"]>=0]
        self.assertEqual(len(b),2572)
        self.assertGreater(counts(b,"db")[-1],0)
        b["target"] = b["alternate"]
        self.assertLess(counts(b,"db")[-1],0)

    def test_chart(self):
        self.assertEqual(digest((HERE/"charts.csv").read_bytes()),
                         "6584d1b56b369272aa9287f068140b82fb84c698b4c1990c24f0d42fe6ef35f1")
        results, cells = compare(self.a)
        self.assertEqual(cells,88)
        for mode in ("one","expanded"):
            self.assertEqual([results[mode,k] for k in range(5)], [8,9,1,9,6])

    def test_provenance(self):
        with (HERE/"Sources.csv").open() as f:
            manifest = list(csv.DictReader(f))
        self.assertEqual(len({r["file"] for r in manifest}),17)
        self.assertEqual(sum(r["use"]=="extract" for r in manifest),7)
        self.assertEqual(sum(r["use"]=="audit" for r in manifest),5)
        for r in manifest:
            self.assertRegex(r["sha256"],r"^[a-f0-9]{64}$")
            self.assertTrue(r["url"].endswith("/"+r["file"]))


if __name__ == "__main__":
    unittest.main()
