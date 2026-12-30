"""Offline mechanical checks for the synthetic movies and the captured numeric responses."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import measure
import motion
import matched

equal = np.testing.assert_array_equal


class Video(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = motion.load()

    def test_artifacts(self):
        shapes = {"order":(4,16), "digests":(33,32), "logits":(33,4,174), "means":(33,4,13,384),
                  "responses":(33,4,2,384), "sample":(33,4,384), "probes":(4,), "joint":(4,2,174)}
        self.assertEqual(set(self.data),set(shapes))
        for k,v in self.data.items():
            self.assertEqual(v.shape,shapes[k],k)
            self.assertTrue(np.isfinite(v).all(),k)
            if k not in ("order","digests","probes"):
                self.assertEqual(v.dtype,np.dtype("float32"))
        equal(self.data["probes"],[1,8,15,22])

    def test_archive_digest(self):
        expected = "f608b5e0910e82fb979f86a56f54cccc4a59f27dfad65ee792e215d2ce1bc8e4"
        self.assertEqual(measure.file_digest(motion.HERE/"evidence.npz"), expected)

    def test_numerical_summary(self):
        # Independent check by averaging over one factor at a time.
        def anova(y):
            table = y.reshape(24,2,2,-1)
            residual = table-table.mean((1,2),keepdims=True)
            slot = residual.mean(1,keepdims=True)
            block = residual.mean(2,keepdims=True)
            mult = residual-slot-block
            parts = (slot,block,mult)
            e = np.stack([(m*m).mean((1,2)).sum(-1) for m in parts],axis=1)
            self.assertTrue((e.sum(1)>0).all())
            np.testing.assert_allclose(e.sum(1),y.var(1).sum(-1),atol=1e-10,rtol=0)
            return e.sum(0)/e.sum(),np.median(e/e.sum(1,keepdims=True),axis=0)

        rows = self.data["logits"][:24].astype(float)
        y = rows-rows.mean(2,keepdims=True)
        all_scores,median = anova(y)
        np.testing.assert_allclose(all_scores,[.85951442,.06840406,.07208151],atol=1e-8,rtol=0)
        np.testing.assert_allclose(median,[.86514526,.06690907,.06751586],atol=1e-8,rtol=0)
        d = rows[:,:,43]-rows[:,:,45]
        np.testing.assert_allclose(anova(d[:,:,None])[0],[.53007461,.46013795,.00978744],atol=1e-8,rtol=0)
        ranks = [(rows[:,j]>=rows[:,j,k,None]).sum(1) for j,k in ((0,43),(3,45))]
        self.assertEqual(int((d[:,0]>d[:,3]).sum()),24)
        self.assertEqual(int(((d[:,0]>0)&(d[:,3]<0)).sum()),23)
        self.assertEqual(int((np.maximum(*ranks)==1).sum()),2)
        near = self.data["logits"][28].astype(float)
        delta = near[1:]-near[0]
        distances = np.linalg.norm(delta-delta.mean(1,keepdims=True),axis=1)
        np.testing.assert_allclose(distances,[2.53508985,2.48801013,.07964842],atol=1e-8,rtol=0)

    def test_equal_distance_supplement(self):
        expected = "81d59a5367e88ed49285c42242eb264168e19e3987709007252ae037673b3902"
        self.assertEqual(measure.file_digest(motion.HERE/"matched.npz"), expected)
        x = matched.movies()
        self.assertEqual(x.shape,(6,16,224,224,3))
        # Recover which frame was used by inspecting its high-center pixel.
        bits = np.all(x[:,:,88,112,:]==motion.BASE,axis=-1).astype(int)
        equal(bits,matched.sequences())
        equal(bits.sum(1),[6]*6)
        o = self.data["order"]
        movies = bits[:,o]
        i,j = np.triu_indices(4,1)
        equal(np.sum(movies[:,i]!=movies[:,j],axis=2),np.full((6,6),8))
        self.assertEqual(len(np.unique(movies.reshape(-1,16),axis=0)),24)
        for movie in movies[-2:].reshape(-1,16):
            equal(movie[[0,-1]],[0,0])
            hist = np.zeros((2,2),int)
            for a,b in zip(movie[:-1],movie[1:],strict=True):
                hist[a,b] += 1
            equal(hist,[[5,4],[4,2]])
        y = matched.load().astype(float)
        self.assertEqual(y.shape,(6,4,174))
        y -= y.mean(2,keepdims=True)
        s,b,r = np.linalg.norm(y[:,1:]-y[:,:1],axis=2).T
        np.testing.assert_allclose(b[-2:],[.37870356,.46481689],rtol=0,atol=1e-8)
        np.testing.assert_allclose(s/r,[1.16187,1.23161,1.50415,.71997,1.14777,.73211],rtol=0,atol=5e-6)

    def test_bad_cache_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"README.md").write_text("wrong file",encoding="utf-8")
            with self.assertRaises(ValueError):
                measure.assets(root)
            self.assertFalse((root/"pytorch_model.bin").exists())

    def test_movie_and_gathers(self):
        # Derive all orders from the destination pair, with no view or reversal.
        idx = [[2*(7-t//2 if b else t//2)+(t%2 ^ s) for t in range(16)]
               for b in (0,1) for s in (0,1)]
        equal(self.data["order"],idx)
        bg = np.array(motion.BASE)
        for i in range(33):
            frames = motion.clip(i)
            equal(self.data["digests"][i],motion.digest(frames))
            kind,color,coords = motion.case(i)
            for image,(row,col) in zip(frames,coords,strict=True):
                y,x = np.nonzero((image!=bg).any(2))
                self.assertEqual((len(y),y.mean(),x.mean()), (709 if kind=="disk" else 961,row,col))
                self.assertTrue((image[y,x] == motion.COLORS[color]).all())
            distinct = len(np.unique(coords[idx],axis=0))
            if 24 <= i < 29:
                self.assertEqual(distinct,[1,2,2,2,4][i-24])
            else:
                self.assertEqual(distinct,4)
        delta = np.any(motion.clip(27)!=motion.clip(28),axis=-1).sum((1,2))
        equal(delta,[0]*15+[62])
        for r,i in enumerate((1,8,15,22)):
            equal(motion.clip(29+r),motion.clip(i).transpose(0,2,1,3))

    def test_projection(self):
        a,b,c,d = self.data["responses"].astype(float).transpose(1,0,2,3)
        samples = np.stack((c[:,0]+d[:,1],d[:,0]+c[:,1],a[:,0]+b[:,1],b[:,0]+a[:,1]),axis=1)
        np.testing.assert_allclose(samples,self.data["sample"],atol=6e-5,rtol=0)
        x = self.data["means"][:,:,0]
        np.testing.assert_allclose(x[:,:2],x[:,2:],atol=2e-6,rtol=0)

    def test_controls(self):
        scores = self.data["logits"]
        for i,a,b in ((24,0,1),(24,0,2),(24,0,3),(25,0,2),(26,0,1),(27,0,3),(27,1,2)):
            equal(scores[i,a],scores[i,b])
        probes = scores[self.data["probes"]]
        np.testing.assert_allclose(probes[:,:2],self.data["joint"],rtol=0,atol=.001)
        self.assertGreater(float(np.abs(probes[:,:2]-probes[:,2:]).max()),.01)


if __name__ == "__main__":
    unittest.main()
