"""A synthetic certificate exercise. No model data. Run with Python and NumPy."""
import numpy as np


def lower(v, b, y, x, shifted):
    """x and shifted [photos, pairs, channels], y [photos] with entries +/-1.

    Returns [photos, pairs, 4], ordered ball, cap, pair, anchor.
    Margins are in distance units unless the reader is constant.
    """
    assert x.shape == shifted.shape and x.ndim == 3 and x.shape[-1] >= 2
    assert y.shape == (len(x),) and np.all(abs(y) == 1)
    assert v.shape == (x.shape[-1],)
    for z in (x, shifted):
        np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1., atol=1e-12, rtol=0.)
    n = np.linalg.norm(v)
    if n == 0:
        return np.broadcast_to((y*b)[:, None, None], (*x.shape[:2], 4))
    beta = y[:, None]*b/n
    s = np.clip(y[:, None]*(x@v)/n, -1., 1.)
    sp = y[:, None]*(shifted@v)/n
    r = np.linalg.norm(shifted-x, axis=-1)
    c = np.clip(1.-.5*r*r, -1., 1.)
    rim = c*s - np.sqrt((1.-s*s)*(1.-c*c))
    return np.stack((s+beta-r, beta+np.where(-s >= c, -1., rim),
                     beta+np.minimum(s, sp), s+beta), axis=-1)


def example():
    h = np.array([.70, .61, .50])
    x = np.column_stack((h, np.full_like(h, .30), np.sqrt(1.-h*h-.30**2)))
    e1, e2 = np.eye(3)[:2]
    shift = .8*x - .6*(e1-h[:, None]*x)/np.sqrt(1.-h*h)[:, None]
    np.testing.assert_allclose(np.linalg.norm(shift-x, axis=1), np.sqrt(.4))
    # Add the sign-balanced mirrors in the question.
    ys = np.repeat([1, -1], 3)
    z = np.vstack([x, -x])[:, None, :]
    zp = np.vstack([shift, -shift])[:, None, :]
    for reader, counts in ((e1, [1, 2, 2, 3]), (e2, [0, 0, 3, 3])):
        m = lower(reader, 0., ys, z, zp)
        np.testing.assert_allclose(m[:3], m[3:])
        rates = (m.min(axis=1)>0).mean(axis=0)
        np.testing.assert_allclose(rates, np.asarray(counts)/3)
        print("reader", reader, "ball, cap, pair and anchor rates", rates)


def check():
    rng = np.random.default_rng(42)
    def unit(t):
        return t/np.linalg.norm(t, axis=-1, keepdims=True)
    y = rng.choice([-1, 1], size=240)
    x = unit(rng.normal(size=(len(y), 8, 6)))
    z = unit(rng.normal(size=x.shape))
    z[:, 0] = x[:, 0]
    z[:, 1] = -x[:, 1]
    # Make the identical and antipodal cases exact, including their norms.
    x[:, :2] = z[:, :2] = np.eye(6)[0]
    z[:, 1] *= -1.
    v = np.eye(6)[0]*2.
    for b in (-2.5, -1.26, 0., 1.26, 2.5):
        m = lower(v, b, y, x, z)
        assert np.min(np.diff(m, axis=-1)) >= -1e-12
        np.testing.assert_allclose(m[:, 0], np.repeat(m[:, 0, :1], 4, axis=-1))
        np.testing.assert_allclose(m[:, 1, 1], -1+y*b/2.)
        # Independently solve the spherical problem using angular distances.
        a = y[:, None]*(x@v)/np.linalg.norm(v)
        r = np.linalg.norm(z-x, axis=-1)
        arc = np.arccos(np.clip(a, -1, 1))+2*np.arcsin(np.clip(r/2, 0, 1))
        beta = y[:, None]*b/np.linalg.norm(v)
        exact = np.cos(np.minimum(arc, np.pi))+beta
        np.testing.assert_allclose(m[..., 1], exact, atol=1e-12)
        # One complete photograph per pass. The disjoint categories must add up.
        ball, cap, pair, anchor = ((m.min(axis=1)>0).astype(int)).T
        costs = np.stack((1-anchor, anchor-pair, pair-cap, cap-ball))
        assert np.all(costs>=0)
        np.testing.assert_array_equal(costs.sum(axis=0), 1-ball)
        # Strict critical radius equivalence where initial accuracy is positive.
        if abs(b) < np.linalg.norm(v):
            crit = 2*np.sin((np.arccos(-beta)-np.arccos(a))/2)
            np.testing.assert_array_equal(m[..., 1]>0, (a+beta>0)&(r<crit))
    flat = lower(v*0., 1., y, x, z)
    np.testing.assert_array_equal(flat[:, :, 0], np.broadcast_to(y[:, None], x.shape[:2]))
    assert (flat==flat[..., :1]).all()
    # Resolve the angle independently from the normalized tangent direction.
    x,z = x[:, 2:],z[:, 2:]
    a = y[:, None, None]*v/np.linalg.norm(v)
    s = (a*x).sum(-1)
    r = np.linalg.norm(x-z, axis=-1)
    c = (x*z).sum(-1)
    t = unit(z-c[..., None]*x)
    rho = -(unit(a-s[..., None]*x)*t).sum(-1)
    drop = .5*r*r*s+r*np.sqrt(1-r*r/4)*np.sqrt(1-s*s)*rho
    np.testing.assert_allclose(drop, (a*(x-z)).sum(-1), atol=1e-12)
    print("Synthetic angular, nesting, threshold and alignment checks passed.")


if __name__ == '__main__':
    example()
    check()
