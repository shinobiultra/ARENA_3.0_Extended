"""Recompute the 256M extension from extension.npz alone. Run python test_extension.py."""
from pathlib import Path
import numpy as np


def audit(file):
    with np.load(file, allow_pickle=False) as t:
        assert t["panel"].item() == "extension"
        assert len(set(t["source"])) == len(set(t["id"])) == len(t["id"]) == 3077
        assert not t["intervention"].any() and len(t["patched"]) == 0
        np.testing.assert_equal(t["prefix"], [19842, 42])
        np.testing.assert_equal(t["letters"], [330, 389])
        top, scores, mass = t["top"], t["logits"].astype(float), t["mass"].astype(float)
        y, breed, rank = t["label"], t["breed"], t["rank"]
    assert scores.shape == (3077, 3, 2, 2, 2) and mass.shape == scores.shape[:-1]
    assert top.shape == (3077, 3, 2, 3) and np.isfinite(scores).all()
    assert ((mass >= 0) & (mass <= 1)).all()
    np.testing.assert_equal(np.bincount(y), [991, 2086])

    # Signed letters make a tie or absent letter unable to count as a disagreement.
    def letter(token):
        return (token == 330).astype(int) - (token == 389)
    delta = scores[..., 0] - scores[..., 1]
    sign = np.sign(delta)
    assert (sign != 0).all()
    first, third = letter(top[..., 0]), letter(top[..., 2])
    prefix = (top[..., 0] == 19842) & (top[..., 1] == 42)
    assert ((first == 0) | (first == sign[..., 0])).all()
    assert ((third == 0) | (third == sign[..., 1])).all()
    natural = prefix * third
    accepted = natural != 0
    early, late = sign[..., 0], sign[..., 1]
    mismatch = natural * early < 0
    target = (1 - 2 * y[:, None, None]) * np.array([1, -1])
    raw = np.stack([z.sum((0, 2)) for z in (prefix, accepted, mismatch)])
    np.testing.assert_equal(raw, [[6145, 6114, 6150], [5558, 5788, 5350], [3628, 2595, 3015]])

    # Resample whole photos in stored order within each breed, cats first.
    rng = np.random.default_rng(314159)
    draws = np.zeros(20000)
    w = np.zeros(len(y))
    rates, omitted = [], []
    for label, count in [(0, 12), (1, 25)]:
        groups = np.unique(breed[y == label])
        assert len(groups) == count
        by_breed = []
        for g in groups:
            rows = breed == g
            n = rows.sum()
            assert np.all(y[rows] == label)
            np.testing.assert_equal(rank[rows], np.arange(16, 16 + n))
            w[rows] = .5 / (count * n)
            events = mismatch[rows, 0].sum(1)
            by_breed.append(events.mean() / 2)
            indices = rng.integers(0, n, size=(len(draws), n))
            draws += events[indices].sum(1) / (4 * n * count)
        rates.append(np.array(by_breed))
    for j in (0, 1):
        for i in range(len(rates[j])):
            omitted.append((np.delete(rates[j], i).mean() + rates[1-j].mean()) / 2)
    np.testing.assert_allclose(w.sum(), 1.)
    def average(z):
        return np.tensordot(w, z.mean(axis=2), axes=(0, 0))
    def blank(z):
        return w @ z.mean(axis=1)
    def near(actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    d, c = average(mismatch)[0], average(accepted)[0]
    lower = np.quantile(draws, .05, method="linear")
    near([d, c, lower, mismatch[:, 0].mean(), d + 1 - c],
         [.5370099785344402, .88328023839797, .5270299609541883,
          .5895352616184596, .6537297401364704])
    near([min(omitted), max(omitted), np.min(np.concatenate(rates)), np.max(np.concatenate(rates))],
         [.5270748520893206, .5469612157256842, 1/6, 71/84])
    near([v.mean() for v in rates], [.38559388487403384, .6884260721948464])

    # All six rows in extension.txt, checked at the report's six significant digits.
    margin = average(delta * target[..., None])
    correct = sign == target[..., None]
    both = np.tensordot(w, correct.all(axis=2), axes=(0, 0))
    forced = np.stack([average(mass), margin, average(correct), both,
                       average(sign > 0), average(sign < 0)], axis=-1)
    observed = np.stack([average(prefix), average(accepted), average(natural == target),
                         average(mismatch)], axis=-1)
    def printed(arr):
        return np.array([[float(f"{v:.6g}") for v in row] for row in arr])
    np.testing.assert_equal(printed(forced.reshape(6, 6)), [
        [.237626, .0722258, .582973, .243082, .608708, .391292],
        [.832372, .502031, .545707, .0919094, .0466988, .953301],
        [.233085, -.0238338, .468101, .0168267, .350743, .649257],
        [.890461, .0880659, .499881, 0., .000360011, .99964],
        [.224668, .0544447, .562553, .255956, .541755, .458245],
        [.796549, .416306, .522812, .0466162, .0243002, .9757]])
    np.testing.assert_equal(printed(observed), [
        [.997759, .88328, .459457, .53701],
        [.989923, .942033, .474033, .324215],
        [.998999, .83936, .399934, .471977]])
    near(margin[1] - margin[2], [-.07827851428382697, -.32823972447365873])

    # Post hoc format and precision checks in Extension.md.
    tab = [[((early[:, 0] == u) & (natural[:, 0] == v)).sum() for v in (1, -1, 0)]
           for u in (1, -1)]
    np.testing.assert_equal(tab, [[137, 3579, 313], [49, 1793, 283]])
    assert (early[:, 0] != late[:, 0]).sum() == 3933
    assert ((~prefix[:, 0]) & (third[:, 0] != 0)).sum() == 5
    np.testing.assert_equal(first[:, 0] != 0, ~prefix[:, 0])
    direct = natural[:, 0] + first[:, 0]
    near([blank(direct != 0), blank(direct * early[:, 0] < 0)], [.8855215670281875, d])
    small = np.abs(delta[:, 0]) < .004
    np.testing.assert_equal(small.sum((0, 1)), [57, 7])
    near(blank(mismatch[:, 0] & ~small[..., 0]), .5323819163437494)
    exceptions = late[:, 1] > 0
    assert exceptions.sum() == 3 and exceptions.any(1).sum() == 2
    assert (y[exceptions.any(1)] == 1).all() and not correct[:, 1, :, 1].all(1).any()
    print("Blank disagreement, coverage, fifth percentile", d, c, lower)
    print("Forced A/B versus strict A, B and unparsed counts", np.asarray(tab).tolist())
    print("Word minus ink margins", margin[1] - margin[2])


def test_extension():
    audit(Path(__file__).with_name("extension.npz"))


if __name__ == "__main__":
    test_extension()
