"""Audit the local release without downloading anything or executing the model."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.stats import binomtest

from bursts import CLIPS, HERE, N, PROMPTS, SR, load, sha, source


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.h, cls.meta = load()
        cls.m = np.diff(cls.s, axis=-1)[...,0].mean(2)
        cls.gates = np.genfromtxt(HERE/"Gates.csv", names=True, delimiter=",")

    def test_receipts(self):
        for name,value in self.meta["provenance"].items():
            self.assertEqual(value,sha(HERE/name))
        self.assertEqual(tuple(self.meta["prompts"]),PROMPTS)
        self.assertLess(self.meta["max_joint_error"],2e-6)
        self.assertEqual(self.meta["joint_checks"],2)
        audit = json.loads((HERE/"Followup.json").read_text())
        self.assertEqual(audit["primary_run"],sha(HERE/"Run.json"))
        for name in ("Gates.csv","freeze.py"):
            self.assertEqual(audit[name],sha(HERE/name))
        with (HERE/"Assets.csv").open(newline="") as f:
            entries = list(csv.DictReader(f))
        self.assertEqual(len(entries),8)
        self.assertEqual(len(set(x["file"] for x in entries)),8)
        self.assertTrue(all(int(x["bytes"])>0 and len(bytes.fromhex(x["sha256"]))==32 for x in entries))

    def test_corrupt_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("Run.json","Scores.csv","Readout.csv"):
                (out/name).write_bytes((HERE/name).read_bytes())
            with (out/"Scores.csv").open("a") as f:
                f.write("unexpected record\n")
            with self.assertRaises(ValueError):
                load(out)

    def test_sources(self):
        def fill(x):
            copies = np.concatenate([x] * (10*SR//len(x)))
            return np.r_[copies,np.zeros(10*SR-len(copies),np.float32)]
        with (HERE/"Scores.csv").open(newline="") as f:
            energies = np.array([float(r["energy"]) for r in csv.DictReader(f)]).reshape(N,6)
        for i in range(N):
            onset,width,x,clips = source(i)
            self.assertEqual((onset,width),(self.h["onset_ms"][i],self.h["duration_ms"][i]))
            self.assertEqual("".join(clips),CLIPS)
            self.assertTrue(all(len(w)==10*SR for w in clips.values()))
            np.testing.assert_array_equal(fill(x),clips["B"])
            for n in (1,2):
                np.testing.assert_array_equal(fill(np.pad(x,(0,n))),clips["A"])
            observed = [np.sum(w.astype(float)**2) for w in clips.values()]
            np.testing.assert_allclose(observed,energies[i],rtol=1e-10)
            np.testing.assert_allclose(energies[i]/energies[i,0],[1,2,1,1,2,2],rtol=2e-7)
            self.assertLess(max(np.abs(w).max() for w in clips.values()),1.)
        self.assertEqual(len(np.unique(self.h["source"])),48)

    def test_primary(self):
        g = 1e-5
        a,b,l,e,gain,r = self.m.T
        k = int((a+g < b-g).sum())
        self.assertEqual(k,6)
        np.testing.assert_allclose(binomtest(k,N).proportion_ci(),[.047283760,.252460509],atol=1e-8)
        self.assertEqual(int((a < -g).sum()+(b > g).sum()),35)
        np.testing.assert_array_equal(np.flatnonzero((a < -g)&(b > g)),[12])
        self.assertTrue(np.all(self.s[:,:2,0,1] < self.s[:,:2,0,0]-g))
        cue = self.s[:,1,:,1]+self.s[:,0,:,0]-self.s[:,0,:,1]-self.s[:,1,:,0]
        np.testing.assert_array_equal((cue>2*g).sum(0),[37,4,5])
        np.testing.assert_allclose([(b-a).mean(),(e-(a+l)/2).mean(),(b-gain).mean(),
                                    (l-a).mean(), (r-b).mean()],
                                   [-.00533328,-.00667130,-.00433921,.00583848,.00035000],atol=1e-8)
        # Disjoint feasible intervals certify one training success as optimal.
        bounds = sorted((x+g,y-g) for x,y in zip(a[:24],b[:24]) if x+g<y-g)
        self.assertEqual(len(bounds),2)
        self.assertLess(bounds[0][1],bounds[1][0])
        self.assertLess(bounds[1][0],0.)
        self.assertGreater(bounds[1][1],0.)
        pair = self.s[:,:2].mean(2)
        audio = (pair[:,0,0]>pair[:,1,0]) & (pair[:,1,1]>pair[:,0,1])
        np.testing.assert_array_equal(np.flatnonzero(audio),[4])

    def test_gate_replay(self):
        h,t = self.h,self.gates
        np.testing.assert_array_equal(t["source"],np.arange(N))
        self.assertTrue(np.isfinite(t.view(float)).all())
        self.assertLess(t["endpoint_error"].max(),2e-6)
        a,b = self.m.T[:2]
        np.testing.assert_array_equal(t["opened"]+t["closed"],h["switches"])
        v,w = h["rA"]*a, h["rB"]*b
        p = h["d_dot_tangent"]
        np.testing.assert_allclose(w-v-p,h["d_dot_gate"],atol=2e-6)
        jac = (p-a*h["v_dot_tangent"]/h["rA"])/h["rA"]
        np.testing.assert_allclose(jac,h["autograd"],atol=2e-7)
        np.testing.assert_array_equal(np.sign(jac),np.sign(b-a))
        denominator = np.sqrt(h["rA"]**2 + 2*h["v_dot_tangent"] + t["p_squared"])
        np.testing.assert_allclose((v+p)/denominator,t["held"],atol=2e-6)


    def test_intervention_outcomes(self):
        a,b = self.m.T[:2]
        held,no_open = self.gates["held"],self.gates["no_open"]
        np.testing.assert_array_equal(np.sign(held-a),np.sign(b-a))
        np.testing.assert_array_equal(np.flatnonzero(np.sign(no_open-a)!=np.sign(b-a)),[12])
        np.testing.assert_array_equal(np.flatnonzero((held>1e-5)!=(b>1e-5)),[17])
        np.testing.assert_array_equal(np.flatnonzero((no_open>1e-5)!=(b>1e-5)),[12])
        np.testing.assert_array_equal(np.flatnonzero((a< -1e-5) & (held>1e-5)),[12])
        self.assertFalse(np.any((a< -1e-5) & (no_open>1e-5)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
