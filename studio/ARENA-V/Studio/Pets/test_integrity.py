"""Mutation tests for the shipped panel validator. All changes are in memory.

Use python test_integrity.py in Studio/Pets. The tests need only the released
Transfer primary archive. Everything else uses synthetic score arrays.
"""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import integrity as audit


def fake_letters():
    n = 4
    d = dict(id=np.arange(n),rank=np.array([0,5,8,17]),label=np.array([0,0,1,1]),
             intervention=np.array([True,True,False,False]),prefix=np.array([19842,42]),
             letters=np.array([330,389]))
    d["logits"] = np.zeros((n,3,2,2,2),np.float32)
    d["logits"][:,0,...,0] = 1.
    d["logits"][:,1,...,1] = 2.
    d["logits"][:,2,...,0] = 3.
    d["mass"] = np.full((n,3,2,2),.2,np.float32)
    d["top"] = np.broadcast_to(np.array([19842,42,330],dtype=np.int64),(n,3,2,3)).copy()
    d["top"][:,1,:,2] = 389
    p = np.zeros((2,3,2,2,2,2),np.float32)
    p[:,0] = d["logits"][:2][:,[2,1]]
    p[:,2] = d["logits"][:2][:,[1,2]]
    d["patched"] = p
    return d


def changed(d, key, index, value):
    out = d.copy()
    out[key] = d[key].copy()
    out[key][index] = value
    return out


class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = Path(os.environ.get("ARENA_TEST_STUDIO",str(audit.STUDIO)))
        cls.training = audit.read(cls.studio/"Transfer"/"primary.npz")

    def test_primary_roster(self):
        d = self.training
        rows = audit.records(d,"primary")
        self.assertEqual(len(rows),592)
        for key in ("id","source","breed","label","rank"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.records({**d,key:d[key][::-1]},"primary")
        bad = changed(d,"source",0,"1"*64)
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            audit.records(bad,"primary")
        with self.assertRaises(ValueError):
            audit.all_records(rows,rows)

    def test_csv_regeneration(self):
        # Synthetic rows only. Assemble the expected CSV independently of csv.writer.
        pool = [(f"fixture_{i}",1,1,i,audit.sha(str(i).encode())) for i in range(3669)]
        pool.sort(key=lambda t:audit.order(t[0]))
        lines = ["id,breed,label,rank,panel,sha256"]
        for key,b,y,r,h in audit.SMOKE:
            lines.append(f"{key},{b},{y},{r},smoke,{h}")
        for key,b,y,r,h in pool:
            part = "primary" if r<16 else "extension"
            lines.append(f"{key},{b},{y},{r},{part},{h}")
        pin = audit.sha(("\r\n".join(lines)+"\r\n").encode())
        with patch.object(audit,"DATASET",pin):
            audit.all_records(pool[:592],pool[592:])
            first = pool[0]
            pool[0] = (*first[:-1],"x"*64)
            with self.assertRaisesRegex(ValueError,"combined roster"):
                audit.all_records(pool[:592],pool[592:])

    def test_metadata(self):
        d = self.training
        audit.metadata(self.studio,"Transfer",d)
        for key,value in (("captions",["cat","dog"]),("models",{}),("code","bad"),
                          ("threads",2),("roster","bad"),("pillow","unverified")):
            config = json.loads(d["config"].item())
            config[key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit.metadata(self.studio,"Transfer",{**d,"config":np.array(json.dumps(config))})
        with self.assertRaisesRegex(ValueError,"prompt changed"):
            fake = dict(panel=np.array("primary"),config=np.array(json.dumps({"ids":[[0]*103]*2})))
            audit.metadata(self.studio,"Order",fake)

    def test_caption_projection(self):
        d = self.training
        audit.transfer(d)
        for key,idx,value in [
            ("clip_tokens",(0,0),0), ("sig_text",(2,0),99), ("clip_bias",(),.2),
            ("sig",(0,0,0),np.nan), ("clip",(1,0,1),1.), ("logits",(0,0,0,0,0),1000.),
        ]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                audit.transfer(changed(d,key,idx,value))

    def test_greedy_and_mass(self):
        d = fake_letters()
        audit.letters(d,False)
        # A forced late A remains inconsistent with B evidence even when
        # the prefix itself was never a natural choice.
        no_prefix = changed(d,"top",(0,1,0,0),17)
        audit.letters(no_prefix,False)
        for k,pos,value in [
            ("top",(0,1,0,2),330),("top",(0,0,0,0),389),
            ("top",(2,0,1,1),-1),("mass",(0,0,0,0),.99),
            ("top",(2,0,1,1),49280),("mass",(0,0,0,1),0.),
            ("mass",(1,1,0,1),np.inf),("prefix",1,17),("letters",0,389),
            ("logits",(0,0,0,0,1),np.nan),
        ]:
            with self.subTest(key=k,pos=pos),self.assertRaises(ValueError):
                audit.letters(changed(no_prefix,k,pos,value),False)
        # torch.argmax returns A on a tied A/B maximum.
        tied = changed(d,"logits",(0,0,0,1,1),1.)
        self.assertEqual(audit.letters(tied,False),1)
        with self.assertRaises(ValueError):
            audit.letters(changed(tied,"top",(0,0,0,2),389),False)

    def test_patch_scope(self):
        d = fake_letters()
        audit.letters(d,True)
        for k,pos,value in [
            ("intervention",0,False),("rank",0,9),("patched",(0,0,0,1,0,0),0.),
            ("patched",(0,2,0,1,0,0),1.),("patched",(0,1,0,1,0,0),np.nan),
        ]:
            with self.subTest(key=k,pos=pos),self.assertRaises(ValueError):
                audit.letters(changed(d,k,pos,value),True)
        d["rank"] += 16
        d["intervention"][:] = False
        d["patched"] = d["patched"][:0]
        audit.letters(d,True)

    def test_frozen_refit(self):
        d = self.training
        ref = audit.refit(d)
        audit.heads(d,ref)
        for k,pos in [("clip",(0,17)),("sig_permuted",(1,2)),("sig_omit",(2,1,1)),("random",0)]:
            with self.subTest(key=k),self.assertRaises(ValueError):
                audit.heads(d,changed(ref,k,pos,ref[k][pos]+.2 if k!="random" else 1-ref[k][pos]))

    def test_complementary_archive(self):
        # Synthetic companion using a primary band as stand-in, no new scores.
        d = self.training
        z = {k:d[k] for k in ("panel","id","source")}
        z.update(clip=d["clip"][:,0],sig=d["sig"][:,0],logits=d["logits"][:,:,0],
                 replay_delta=np.zeros((592,2,2),np.float32),feature_delta=np.zeros((592,2)))
        self.assertEqual(audit.crossed(d,z),(0.,0.))
        for k,pos,value in [
            ("replay_delta",(1,1,1),-.1),("replay_delta",(1,0,0),.0021),
            ("feature_delta",(0,0),-1.),("feature_delta",(0,1),np.nan),
            ("logits",(3,0,0,0),-110.),("source",0,"b"*64),("id",0,"mismatch"),
        ]:
            with self.subTest(key=k),self.assertRaises(ValueError):
                audit.crossed(d,changed(z,k,pos,value))


if __name__=="__main__":
    unittest.main()
