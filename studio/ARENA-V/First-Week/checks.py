"""Regression tests on the supplied arrays, synthetic scores and both local designs."""
from pathlib import Path
import numpy as np
from audit import read, verify, calculate, shift
import order_audit

root = Path(__file__).resolve().parent
assert __debug__
toy = np.zeros((3,2,6,2))
toy[:,0,:,1] = -2
assert (shift(toy)==-1).all()
assert (shift(toy + [150, -43]) == -1).all()
assert (shift(toy + np.array([3,-7])[None,:,None,None]) == -1).all()
assert (shift(toy.transpose(0,3,2,1)) == -1).all()
z,axis = read()
err = verify(z,axis)
wins,probe,margin,hits,plus,minus,d = calculate(z,axis)
assert wins.all() and (probe>0).all() and (plus<minus).all()
assert not hits.all((1,3)).any()
np.testing.assert_equal((margin>0).sum(0),[1,16,6,16,0,0])
np.testing.assert_equal(hits.sum((0,1,3)),[25,24,36,32,26,24])
np.testing.assert_equal([(z['top'][...,1]==k).sum() for k in z['letters']], [0,197,187])
np.testing.assert_allclose([plus.mean(),minus.mean()],[-.74242413,-.41210955],atol=1e-7)
print('Six assignments validated. Maximum reconstructed logit error',err)
with np.load(root/'order.npz',allow_pickle=False) as rec:
    order = dict(rec)
order_audit.verify(order)
assert not set(order['scenes']) & set(z['scenes'])
assert np.array_equal(order['weight'],z['weight']) and np.array_equal(order['gain'],z['gain'])
for control in (False,True):
    eo, hits = order_audit.compare(order, control)
    x,y = eo[:,:,0].T
    np.testing.assert_equal(abs(x+y)<abs(x-y),x*y<0)
    assert (x<0).all() and (y>0).all()
    np.testing.assert_equal(hits.sum((0,2)),[32,32] if control else [16,7])
    mean_errors = [abs(x-y).mean(),abs(x+y).mean()]
    np.testing.assert_allclose(mean_errors, [1.65193880,.24883962] if control else [2.70979255,1.00982124], atol=1e-7)
print('Two listing orders validated, including the control and both error magnitudes.')
