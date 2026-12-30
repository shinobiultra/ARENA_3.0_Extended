"""Small independent checks. Run with python test_replay.py."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest,contextlib,io
import numpy as np
from replay import read,auc,macro,cells,bootstrap,check

class Replay(unittest.TestCase):
    def test_pairs_with_ties(self):
        y=np.array([0,1,1,0,1])
        s=np.array([3,3,1,2,4.])
        W=np.array([[1,2,1,3,1],[1,0,2,1,0],[1,3,0,0,0]])
        out=[]
        for w in W:
            pos=np.repeat(s[y==1],w[y==1])
            neg=np.repeat(s[y==0],w[y==0])
            out.append(np.mean([1 if p>n else .5 if p==n else 0 for p in pos for n in neg]))
        np.testing.assert_allclose(auc(s,y,W),out)
        with self.assertRaises(ValueError):auc(s,y,W*0)
    def test_missing_group(self):
        x=np.array([[1.,0.,1.],[0.,0.,1.]])
        y=np.array([0,1,1])
        w=np.array([[0,1,3],[1,0,0]])
        np.testing.assert_allclose(macro(x,y,w),[[.75,.75],[1,0]])
    def test_numeric_sort(self):
        d=read('math')
        rng=np.random.default_rng(11)
        idx=d['delta_order'][rng.integers(0,4913,4913)]
        full=d['X'][d['indices']][:,:,idx]
        level=np.nanmean(full,2).mean(1)
        np.testing.assert_allclose(bootstrap(d,1)[1][0],level[1:]-level[1],atol=1e-14)
    def test_checkpoint_mutants(self):
        for fault in ['times','runs','names','indices','published','records']:
            d=read('math')
            if fault=='records':
                # Keep the grade encodings aligned but change which checkpoint owns them.
                for field in ('X','hits'):
                    d[field][[3,14]]=d[field][[14,3]]
            elif fault in ('published','indices'):
                d[fault][:,[0,11]]=d[fault][:,[11,0]]
            else:
                d[fault][[2,3]]=d[fault][[3,2]]
            with self.subTest(fault=fault),self.assertRaises(AssertionError):
                check(d)
    def test_receipt_mutants(self):
        for fault in ['score_ci','change_line','published','X','delta_order']:
            d=read('math')
            if fault=='delta_order':d[fault]=d[fault][::-1]
            elif fault=='X':d['X'][3,0]=1.-d['X'][3,0]
            else:d[fault].flat[-1]+=.01
            with self.assertRaises(AssertionError),contextlib.redirect_stdout(io.StringIO()):
                check(d)
if __name__=='__main__':unittest.main()
