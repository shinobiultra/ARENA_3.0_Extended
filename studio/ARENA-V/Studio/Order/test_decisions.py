"""Post hoc calibration and selective decision exercises on the two primary panels.
Run here, or pass --studio pointing to the Studio directory. NumPy only.
"""
import argparse
from pathlib import Path
import numpy as np


def data(studio):
    previous = None
    for name in ('Order', 'Pets'):
        with np.load(studio / name / 'primary.npz', allow_pickle=False) as t:
            assert t['panel'].item() == 'primary'
            y, breed, rank = (t[k] for k in ('label', 'breed', 'rank'))
            assert np.array_equal(np.bincount(y), [192, 400])
            for yy, count in [(0, 12), (1, 25)]:
                ids = np.unique(breed[y == yy])
                assert len(ids) == count
                for b in ids:
                    assert (y[breed == b] == yy).all()
                    np.testing.assert_array_equal(np.sort(rank[breed == b]), np.arange(16))
            assert len(np.unique(t['source'])) == len(np.unique(t['id'])) == 592
            keys = ('id', 'source', 'breed', 'label', 'rank', 'letters', 'prefix')
            if previous is not None:
                for k in keys:
                    np.testing.assert_array_equal(previous[k], t[k])
            previous = {k: t[k] for k in keys}
            scores = t['logits'].astype(np.float64)
            assert scores.shape == (592, 3, 2, 2, 2)
            assert np.isfinite(scores).all()
            d = scores[:, :, :, 1, 0] - scores[:, :, :, 1, 1]
            assert not (d == 0).any()
            yield name, d, y, rank, np.where(y == 0, 25, 12)


def direct(d, y, c):
    """Both answer orders strictly correct after subtracting a common c."""
    return np.where(y == 0, (d[:, 0] > c) & (d[:, 1] < c),
                    (d[:, 0] < c) & (d[:, 1] > c))


def best_offset(d, y, w):
    """Open interval sweep. Visit all endpoints, even those of empty intervals."""
    v = np.unique(d)
    if len(v) < 2:
        return 0., 0
    assert np.all(w > 0) and np.issubdtype(w.dtype, np.integer)
    endpoints = np.searchsorted(v, d)
    lo = endpoints[np.arange(len(y)), 1-y]
    hi = endpoints[np.arange(len(y)), y]
    valid = lo < hi
    changes = np.zeros(len(v), dtype=np.int64)
    np.add.at(changes, lo[valid], w[valid])
    np.add.at(changes, hi[valid], -w[valid])
    depth = np.cumsum(changes)
    assert np.min(depth) >= 0 and depth[-1] == 0
    i = int(np.argmax(depth[:-1]))
    c = (v[i] + v[i+1]) * .5
    assert v[i] < c < v[i+1]
    return float(c), int(depth[i])


def check_optimum(d, y, w):
    """An independent direct comparison at every boundary and midpoint."""
    v = np.unique(d)
    points = np.sort(np.r_[v, .5*(v[1:]+v[:-1]), v[0]-1., v[-1]+1.])
    score = np.array([w @ direct(d, y, c) for c in points])
    c, best = best_offset(d, y, w)
    assert best == score.max() == w @ direct(d, y, c)
    if len(v) > 1:
        best_mid = next((a+b)*.5 for a,b in zip(v[:-1], v[1:])
                        if w @ direct(d, y, (a+b)*.5) == best)
        assert c == best_mid
    return c, best


def check_calibration(name, d, y, rank, w):
    # Rank 0 to 7 supplies the calibration images, always on blank.
    train = rank < 8
    test = ~train
    assert w[train].sum() == w[test].sum() == 4800
    c, val = check_optimum(d[train, 0], y[train], w[train])
    print(name, 'blank offset', c, 'calibration units', val, 'of 4800')
    tally = []
    for k in (0, 2, 1):
        odds, target, weights = d[test, k], y[test], w[test]
        _, hindsight = check_optimum(odds, target, weights)
        raw = weights @ direct(odds, target, 0.)
        new = weights @ direct(odds, target, c)
        two = weights @ ((1-2*target)*(odds[:, 0]-odds[:, 1]) > 0.)
        local = (
            np.sign(odds[:, 0]-odds.mean(1)) == 1-2*target
        ) & (
            np.sign(odds[:, 1]-odds.mean(1)) == 2*target-1
        )
        assert weights @ local == two
        assert max(new, raw) <= hindsight <= two
        tally.append([raw, new, hindsight, two])
    print('Blank, ink and wrong. Raw, calibrated, hindsight and two-query units.')
    print(np.array(tally))
    if name == 'Order':
        assert c == -1.6777982711791992 and val == 4557
        expected = [[3471,4656,4656,4788],[3719,4558,4642,4763],[0,50,150,310]]
    else:
        assert c == -1.2578449249267578 and val == 3847
        expected = [[562,3636,3671,4559],[262,3287,3393,4595],[0,210,1225,2707]]
    np.testing.assert_array_equal(tally, expected)


def check_selective(name, d, y, w):
    # Decode into species space directly. Agreement means opposite letters.
    first_cat = d[:, :, 0] > 0
    second_cat = d[:, :, 1] < 0
    agree = first_cat == second_cat
    correct = first_cat == (y == 0)[:, None]
    assert np.array_equal(agree, (d[:, :, 0]*d[:, :, 1]) < 0)
    print(name, 'agreement counts by band (blank, wrong, ink)', agree.sum(0))
    if name == 'Pets':
        assert not agree[:, 1].any()
        assert agree[:, 0].sum() == 37
        return
    a, b = agree[:, 0], agree[:, 1]
    assert correct[a, 0].all() and not correct[b, 1].any()
    cells = np.stack((a & b, a & ~b, ~a & b, ~a & ~b), axis=-1)
    np.testing.assert_array_equal(cells[y == 0].sum(0), [4,130,0,58])
    np.testing.assert_array_equal(cells[y == 1].sum(0), [200,111,55,34])
    np.testing.assert_array_equal(w @ cells, [2500,4582,660,1858])
    B, W = (w @ a)/w.sum(), (w @ b)/w.sum()
    print('Weighted coverage B and W', B, W)
    assert w @ a == 7082 and w @ b == 3160
    alpha = .05
    print('Exposure ceiling at 5% risk, independent then arbitrary',
          alpha*B/(alpha*B+(1-alpha)*W), alpha*B)
    for p in [.04, .10]:
        print('Risk, independent then worst at', p, p*W/((1-p)*B+p*W), p/B)
    # Each construction uses 32 dog images. Both keep the identical accepted roster.
    for cell in (0, 3):
        choice = np.flatnonzero(cells[:, cell] & (y == 1))[:32]
        selected = np.zeros_like(y)
        selected[choice] = 1
        assert w @ selected == 384
        j = np.arange(len(y)), selected
        assert np.array_equal(agree[j], a)
        error = a & ~correct[j]
        assert w @ error == (384 if cell == 0 else 0)
        print('Wrong answers among accepted, integer mass', w @ error, 'of', w @ a)
    # At .1 a deterministic choice attaining each extremum exists too.
    for cell, n_cat, n_dog in [(0, 0, 80), (3, 24, 30)]:
        pick = np.r_[np.flatnonzero(cells[:, cell] & (y == 0))[:n_cat],
                     np.flatnonzero(cells[:, cell] & (y == 1))[:n_dog]]
        assert w[pick].sum() == 960


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    # Endpoint ties, no valid intervals, coinciding bounds and repeated endpoints.
    for d, y, truth in [
        ([[1.,0.],[1.,2.]], [0,1], 1),
        ([[1.,1.],[2.,-1.]], [0,1], 0),
        ([[1.,1.]], [0], 0),
        ([[2.,1.],[1.,2.]], [0,1], 2),
    ]:
        _, value = check_optimum(np.array(d), np.array(y), np.ones(len(y), dtype=int))
        assert value == truth
    for name,d,y,rank,w in data(args.studio):
        check_calibration(name,d,y,rank,w)
        check_selective(name,d,y,w)
    print('All interval, calibration, agreement and exposure cases passed.')


if __name__ == '__main__':
    main()
