"""Offline checks that require only NumPy, SciPy and the local helpers."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import expit
import assets
import balanced
import report
import roster

eq = np.testing.assert_array_equal


def close(got,want,tol=2e-6):
    np.testing.assert_allclose(got,want,rtol=0,atol=tol)


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = roster.load()

    def test_hashes_and_shapes(self):
        shapes = {"steps":(20,),"addresses":(2,),"ids":(5,16,8,13),"labels":(5,16,2),
                  "margin":(20,5,16,8),"swaps":(20,5,16,8,24),"focus":(20,5,16,8,2,9),
                  "profiles":(20,5,16,24,7)}
        self.assertEqual(set(self.a),set(shapes))
        for name,shape in shapes.items():
            value = self.a[name]
            self.assertEqual(value.shape,shape)
            self.assertEqual(value.dtype, np.dtype("int64" if name in ("steps","ids","labels","addresses")
                                                   else "float32"))
            self.assertTrue(np.isfinite(value).all())
        eq(self.a["steps"],assets.STEPS)
        self.assertTrue(all(x<y for x,y in zip(assets.STEPS,assets.STEPS[1:])))
        for key in ("sha256","revision"):
            self.assertEqual(len(set(x[key] for x in assets.PINS["checkpoints"])),20)
        hashes = (roster.HERE/"checksums.txt").read_text().splitlines()
        for line in hashes:
            h,name = line.split()
            self.assertEqual(assets.digest(roster.HERE/name),h,name)

    def test_reject_unrecognized_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for filename in ("README.md","config.json","step0.safetensors"):
                (root/filename).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                assets.metadata(root)
            with self.assertRaises(ValueError):
                assets.checkpoint(root,0)

    def test_rosters(self):
        ids,labels = roster.stimuli()
        eq(ids,self.a["ids"])
        eq(labels,self.a["labels"])
        self.assertFalse(set(ids[0,...,1:].flat) & set(ids[1:,...,1:].flat))
        eq(ids[1:,:,:,:11],np.broadcast_to(ids[1:2,:,:,:11],(4,16,8,11)))
        eq(ids[1,:,:,:12],ids[2,:,:,:12])
        eq(ids[1,:,:,-1],ids[3,:,:,-1])
        eq(ids[1,:,:,-1],ids[4,:,:,-1])
        self.assertTrue((ids[...,0]==0).all())
        eq(np.unique(ids.reshape(-1,13),axis=0).shape,(640,13))
        for f,group in enumerate(ids):
            for i,cube in enumerate(group):
                for j,seq in enumerate(cube):
                    self.assertEqual(len(set(seq[1:])),(11,11,12,10,10)[f])
                    # Reconstruct the rival positions from the actual cue, independently of bit arithmetic.
                    keys = seq[[2,7]]
                    label = seq[[3,8]]
                    if f==2:
                        self.assertNotIn(seq[-1],seq[:-1])
                        key = ids[1,i,j,-1]
                    else:
                        key = seq[-1]
                    which = np.flatnonzero(keys==key).item()
                    self.assertEqual((1 if which==0 else -1),roster.signs()[0][j])
                    self.assertEqual(label[which],labels[f,i][[0,1,1,0,1,0,0,1][j]])
                    if f>=3:
                        self.assertEqual(seq[-2],seq[(1,6)[which if f==3 else 1-which]])

    def test_locked_addresses(self):
        dev = self.a["profiles"][-1,0].astype(float).mean(0)
        a,b = self.a["addresses"]
        self.assertEqual(a,np.argmax(dev[:,2]))
        cand = [h for h in range(24) if h//4==a//4 and h!=a]
        self.assertEqual(b,sorted(cand,key=lambda h:(abs(dev[h,0]-dev[a,0]),h))[0])

    def test_replay_focus(self):
        detail = self.a["focus"].astype(float)
        p,q,d,u,v,b,g,local,swap = np.moveaxis(detail,-1,0)
        self.assertTrue(((p>=0)&(q>=0)&(p+q<=1.000001)&(g>0)).all())
        eq(swap,self.a["swaps"][...,self.a["addresses"]])
        s = np.array([1,-1,1,-1,-1,1,-1,1])[:,None]
        t = np.array([1,1,-1,-1,1,1,-1,-1])[:,None]
        m = self.a["margin"][...,None].astype(float)
        close((p+q)*expit(d),p)
        change = (p*u+q*v)-(q*u+p*v)
        close(b+g*(m-b-change),local,3e-4)
        xy = [p+q,s*(2*expit(d)-1),s*(p-q),t*(u-v),s*t*change,s*t*(m-local),s*t*(m-swap)]
        independent = np.stack([x.mean(axis=-2) for x in xy],axis=-1)
        close(independent,self.a["profiles"][:,:,:,self.a["addresses"]],1e-5)

    def test_replay_all_effects(self):
        # Third finite difference divided by eight. The cube order is key, label, query.
        diff = self.a["margin"][...,None].astype(float)-self.a["swaps"]
        by_bit = diff.reshape(20,5,16,2,2,2,24)
        for axis in (5,4,3):
            by_bit = (by_bit.take(0,axis=axis)-by_bit.take(1,axis=axis))/2
        close(by_bit,self.a["profiles"][...,6])
        # First-layer conditional choice cannot know the order of the key letters.
        close(self.a["profiles"][:,:,:,:4,1],0.,1e-6)
        # No later block follows the final layer's write.
        close(self.a["profiles"][:,:,:,-4:,5],self.a["profiles"][:,:,:,-4:,6],2e-5)


    def test_matched_size(self):
        extra = balanced.load()
        eq(extra["steps"],self.a["steps"][6:])
        self.assertEqual(extra["dose"].shape,(16,8))
        self.assertEqual(extra["edited"].shape,(14,16,8,3))
        self.assertTrue(np.isfinite(extra["edited"]).all())
        for i in range(16):
            for j in range(8):
                tokens = self.a["ids"][1,i,j]
                left = tokens[2]==tokens[12]
                p = self.a["focus"][6:,1,i,j,:,:2].astype(float)
                trial = extra["dose"][i,j]
                self.assertEqual(trial,p[...,0 if left else 1].min()/2)
                self.assertGreater(trial,0)
                moved = p+trial*np.array([-1,1] if left else [1,-1])
                self.assertTrue((moved>=0).all() and (moved<=1).all())
                close(moved.sum(-1),p.sum(-1))

    def test_forecast_decisions(self):
        extra = balanced.load()
        d = report.analyze(self.a,extra)
        a,b = d["heads"]
        self.assertEqual((a,b),(15,13))
        base = d["intact"]
        self.assertEqual(int((base[-1,1]>0).sum()),121)
        self.assertEqual(int((base[-1,3]>0).sum()),128)
        self.assertEqual(int((base[-1,4]>0).sum()),114)
        close(base[-1,1:].mean((1,2)),[1.89919,.02269,3.11041,1.69720],6e-6)
        close(d["adjusted"][[6,-1]].mean(1),[[3.360,1.133],[.723,2.955]],.001)
        eq((d["adjusted"][[6,-1],:,0]>d["adjusted"][[6,-1],:,1]).sum(1),[16,0])
        before,after = base[[6,-1],1,...,None],d["swapped"][[6,-1],1]
        eq(((before>0)&(after<0)).sum((1,2)),[[96,12],[7,106]])
        self.assertFalse(((before<0)&(after>0)).any())
        moved = d["transfer"][[0,-1]]
        close(moved.mean((1,2)),[[.538314,.190711,.733046],[.240516,.865746,1.110671]],1e-6)
        bigger = (moved[...,0]-moved[...,1]).mean(-1)>0
        eq(bigger.sum(1),[15,0])
        close(d["fixed"][[0,-1]].mean((1,2)),[[.301829,.120651],[.187431,.532888]],1e-6)


if __name__=="__main__":
    unittest.main()
