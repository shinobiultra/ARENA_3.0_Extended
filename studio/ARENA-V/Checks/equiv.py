"""Deterministic geometry checks. No learned parameters or remote data."""
import math
import numpy as np

def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)

A = np.array([[-1., 2.], [2., -1.]])
D = np.array([[1., 2.], [2., 1.]])
M = np.array([(np.outer(a, d)+np.outer(d, a))/2 for a, d in zip(A, D)])
close(M, [np.diag([-1, 4]), np.diag([4, -1])])
close(np.sum(A*D, axis=1), [3, 3])
for p in np.linspace(0., 1., 101):
    W = p*M[0] + (1.-p)*M[1]
    close(np.linalg.eigvalsh(W), sorted([4-5*p, 5*p-1]))
    assert (np.linalg.eigvalsh(W)[0] > 1e-10) == (.2 < p < .8)
close(np.linalg.eigvalsh(.9*M[0]+.1*M[1]), [-.5, 3.5])
for theta in np.arange(361)*np.pi/180:
    u = np.array([np.cos(theta), np.sin(theta)])
    eff = (A@u)*(D@u)
    close(eff, u@M@u)
    close(eff.mean(), 1.5)

# Check the higher-rank certificate with a separate non-diagonal example.
rng = np.random.default_rng(128)
a, d = rng.normal(size=(2, 19, 5))
W = (a.T@d+d.T@a)/38
ev, V = np.linalg.eigh(W)
for k in range(1, 6):
    def effect(Q):
        return ((a@Q)*(d@Q)).sum()/len(a)
    lo, hi = ev[:k].sum(), ev[-k:].sum()
    close(effect(V[:, :k]), lo)
    close(effect(V[:, -k:]), hi)
    for _ in range(40):
        Q, _ = np.linalg.qr(rng.normal(size=(5, k)))
        assert lo-1e-11 <= effect(Q) <= hi+1e-11
close(lo, np.trace(W))
P = np.diag([1., 0.])
for t in range(-32, 33):
    S = np.array([[1., t], [0., 1.]])
    reader, move = A[0] @ np.linalg.inv(S), S @ D[0]
    close(reader @ move, 3.)
    close(reader @ P @ move, -(1+2*t))
    close(reader @ S @ P @ np.linalg.inv(S) @ move, -1.)
    close(S @ P @ np.linalg.inv(S), [[1., -t], [0., 0.]])
    effects=np.sum((A@np.linalg.inv(S)@P@S)*D,axis=1)
    close(effects,[-1-2*t,4+2*t])
    close(effects.mean(),1.5)
close(D.T@A,3*np.eye(2))
S = np.diag([1., 3.])
values = np.diag([2., 1.])
close(np.linalg.norm(values*.5, axis=0), [1., .5])
close(np.linalg.norm(S@values*.5, axis=0), [1., 1.5])
close(np.linalg.inv(S)@S@values*.5, values*.5)
# QuaRot Table 1, non-grouped row and baseline from NeurIPS 2024.
close(3.79-3.32, .47)
bits = math.log2(3.79/3.32)
assert round(bits, 3) == .191
print('Common axis mean = 1.5, 90% A interval = [-0.5, 3.5], extra bits/token', round(bits, 6))
