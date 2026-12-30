"""Offline geometry, fit, score and transfer checks. Accept a Studio path for staging."""
import csv
from pathlib import Path
import sys
import numpy as np
from replay import (HERE, STUDIO, read, subset, moments, conditional, least_change,
                    project, evaluate)
from robustness import RADII, survival, evaluate_radii


def equal_records(rows, path):
    with open(path, newline='', encoding='utf-8') as f:
        for obs, target in zip(rows, csv.DictReader(f), strict=True):
            assert list(obs) == list(target)
            assert obs['method'] == target['method']
            np.testing.assert_allclose([v for k, v in obs.items() if k != 'method'],
                                       [float(v) for k, v in target.items() if k != 'method'],
                                       atol=2e-8, rtol=2e-8)


def small_examples():
    # Two axes, correlation 3/5. Distinct orthogonal and least-change policies.
    R = np.array([[1., .6], [0., .8]])
    D = np.array([[1.], [0.]])
    A = least_change(D, R)
    np.testing.assert_allclose(A[:, 0], [1., -.6])
    S = R.T @ R
    for t in np.arange(-3, 4)/2:
        B = np.array([[1.], [t]])
        cost = B.T @ S @ B
        np.testing.assert_allclose(cost, .64 + (t+.6)**2)
    U = np.zeros(2)
    # A forgotten first coordinate and two exact boundary ties.
    q = np.array([[[0., 0.], [2., 2.], [-3., 1.]],
                  [[0., 0.], [3., -2.], [4., -2.]]])
    norm, curve = survival(q, np.array([0,1]), np.array([.5,.5]), U, D, D, np.ones(2),
                           [0., .5, 1., 1.5, 2.])
    np.testing.assert_allclose(norm, 1)
    np.testing.assert_allclose(curve, [1.,1.,.5,.5,0.])
    try:
        least_change(np.column_stack([D, D]), R)
    except ValueError:
        pass
    else:
        raise AssertionError('Dependent constraints were accepted.')


def numerical(p):
    x, y, w = subset(p, 0)
    z, t, b = subset(p, 2)
    u = p['w']
    for i, size in enumerate([1776,444,857]):
        panel, label, wt = subset(p, i)
        assert panel.shape == (size, 3, 512)
        for k in (0, 1):
            np.testing.assert_allclose(wt[label == k].sum(), .5)
    assert np.array_equal((p['x'] @ u)>0, p['ref']>0)
    mu, d, R = moments(x,w)
    # Direct covariance sum in a different order from the QR factorization.
    C = sum((x[:,j]-mu).T @ ((x[:,j]-mu) * w[:,None])/2 for j in (1,2))
    np.testing.assert_allclose(R.T @ R,C,atol=1e-14)
    pair = conditional(x,y,w)
    np.testing.assert_allclose(pair.mean(1),d,atol=1e-13)
    for D in (d[:,None],pair):
        A = least_change(D,R)
        H = np.linalg.solve(C,D)
        B = H @ np.linalg.inv(D.T @ H)
        np.testing.assert_allclose(A,B,atol=5e-8,rtol=2e-8)
        M = np.eye(len(u))-D@A.T
        np.testing.assert_allclose(M@D,0.,atol=1e-12)
        np.testing.assert_allclose(M@M,M,atol=1e-12)
        edited = project(x,mu,D,A)
        np.testing.assert_allclose(w @ edited[:,1],mu,atol=1e-12)
        np.testing.assert_allclose(w @ edited[:,2],mu,atol=1e-12)
        # Feasible perturbation must have zero cost cross term at the optimum.
        V = np.random.default_rng(42).standard_normal(M.shape) @ M
        np.testing.assert_allclose(np.sum((M-np.eye(len(u))) @ C * V),0.,atol=1e-10)
        # Use a full matrix calculation to independently reconstruct the curve.
        scores = ((z-mu) @ M.T + mu) @ u
        low = scores[:,1:] * (1.-2*t[:,None])
        v_norm = np.linalg.norm(M.T @ u)
        rates = [b @ ((low > r*v_norm).all(axis=1)) for r in RADII]
        norm, actual = survival(z,t,b,mu,D,A,u,RADII)
        np.testing.assert_allclose(norm,v_norm)
        np.testing.assert_allclose(actual,rates)
        assert np.all(np.diff(actual) <= 1e-14)
        if D.shape[1]==1:
            assert (low.min(-1)>0).sum()==852
            np.testing.assert_allclose(rates[3],.583363,atol=1.e-6)
    return True


if __name__ == '__main__':
    small_examples()
    p=read(Path(sys.argv[1]) if len(sys.argv)>1 else STUDIO)
    numerical(p)
    equal_records(evaluate(p), HERE/'observed.csv')
    equal_records(evaluate_radii(p), HERE/'radii.csv')
    print('All checks passed for the two fits, controls, six rows and 40 stress-test cells.')
