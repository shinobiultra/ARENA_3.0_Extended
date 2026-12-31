"""A synthetic 12 by 12 grid. Works only with the synthetic sign task."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

r, c = np.indices((12, 12))
bar = ((c == 5) & (r > 0) & (r < 11)).astype(float) - ((r == 5) & (c > 0) & (c < 11))
weave = (bar == 0) * (-1.)**(r+c)
raw = np.stack([bar, weave]).reshape(2, 144)
sizes = np.linalg.norm(raw, axis=1)
B = raw / sizes[:, None]
QUESTIONS = {1: 'Was the source stencil vertical?', -1: 'Was the source stencil horizontal?'}


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    q: np.ndarray
    y: np.ndarray
    faint: np.ndarray
    aligned: np.ndarray

    @property
    def z(self):
        return self.q * self.y

    @property
    def h(self):
        return (self.x - .5) @ B.T


def panel(seed, n, p=.95, f=.25):
    """One independent sign and one binary question per row."""
    gen = np.random.default_rng(seed)
    q = gen.choice([-1, 1], n)
    z = gen.choice([-1, 1], n)
    faint = gen.random(n) < f
    aligned = gen.random(n) < p
    a = gen.normal(np.where(faint, .068, .18), .047).clip(-.12, .30)
    b = gen.normal(.038, .010, n).clip(-.06, .08) * (2 * aligned - 1)
    x = .5 + (z * a)[:, None] * raw[0] + (z * b)[:, None] * raw[1]
    x += gen.uniform(-.05, .05, x.shape)
    return Panel(x, q, z*q, faint, aligned)


def fit(d, eps=0., reg=.015):
    """Two-sided contrast axes with nonnegative readout. Exact for interior pixels."""
    if eps < 0 or np.min(np.minimum(d.x, 1-d.x)) < eps:
        raise ValueError("This objective requires interior images.")
    signed = d.z[:, None] * d.h - eps * sizes

    def objective(w):
        margins = signed @ w
        val = np.logaddexp(0, -margins).mean() + reg * (w @ w) / 2
        grad = -(expit(-margins) @ signed) / len(margins) + reg*w
        return val, grad

    ans = minimize(objective, [1., 1.], jac=True, bounds=[(0, None)]*2, tol=1e-12)
    if not ans.success:
        raise RuntimeError(ans.message)
    return ans.x


def fixture():
    return panel(802, 2000), panel(803, 800)


def margins(d, w, eps=0.):
    if eps < 0 or np.min(np.minimum(d.x, 1-d.x)) < eps:
        raise ValueError("Expected interior pixels")
    return d.z * (d.h @ w) - eps * np.linalg.norm(w @ B, 1)
