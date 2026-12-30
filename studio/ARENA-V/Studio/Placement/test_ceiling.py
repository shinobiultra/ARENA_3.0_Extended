"""Reproduce the post hoc paired table and oracle bound in Ceiling.md using main.npz."""
from pathlib import Path
import numpy as np


def audit(file):
    with np.load(file, allow_pickle=False) as data:
        np.testing.assert_equal(data["readers"][2:], ["least", "ridge"])
        breed, rank, y = data["breed"], data["rank"], data["y"]
        scores = data["scores"][:, :, 2:]
        assert len(set(data["id"])) == len(set(data["sha256"])) == 2368
    order = np.lexsort((rank, breed))
    np.testing.assert_equal(breed[order], np.repeat(np.arange(1, 38), 64))
    np.testing.assert_equal(rank[order], np.tile(np.arange(64), 37))
    np.testing.assert_equal(np.unique(y, return_counts=True), ([-1, 1], [1600, 768]))
    assert np.all(np.ptp(y[order].reshape(37, 64), axis=1) == 0)
    assert scores.shape == (2368, 18, 2) and np.isfinite(scores).all()
    units = np.where(y == 1, 25, 12)
    total = units.sum()
    assert total == 38400

    ok = scores * y[:, None, None] > 0
    J = ok[:, 2:].all(1).astype(int)
    K = ok[:, :2].sum(1)
    dJ, dK = J[:, 1] - J[:, 0], K[:, 1] - K[:, 0]
    table = np.zeros((3, 5), dtype=int)
    np.add.at(table, (dJ + 1, dK + 2), 1)
    np.testing.assert_equal(table, [[0, 0, 6, 0, 0], [0, 1, 2351, 6, 0], [0, 0, 3, 1, 0]])
    assert (K[dJ == -1] == 2).all()
    assert ((J[:, 0] == 1) & (K[:, 0] < 2)).sum() == 3
    assert ((J[:, 0] == 0) & (K[:, 0] == 2)).sum() == 21
    all18 = ok.all(1).astype(int)
    np.testing.assert_equal(all18.sum(0), [2324, 2324])
    delta = all18[:, 1] - all18[:, 0]
    for label, counts in ((1, [3, 2]), (-1, [3, 4])):
        np.testing.assert_equal([(delta[y == label] == t).sum() for t in (-1, 1)], counts)
    assert units @ delta == -13

    oracle = 1 - J[:, 0]
    np.testing.assert_equal([oracle[y == t].sum() for t in (1, -1)], [17, 24])
    numerators = np.column_stack((dJ, dK, oracle)) * units[:, None]
    np.testing.assert_equal(numerators.sum(0), [-37, 85, 713])
    assert 20 * 713 < 19 * 768  # Markov upper bound below .95

    # Accumulate exact integer numerators. The blank denominator is twice the printed one.
    rng = np.random.default_rng(560023)
    draws = np.zeros((20000, 3), dtype=np.int64)
    for group in numerators[order].reshape(37, 64, 3):
        indices = rng.integers(0, 64, size=(len(draws), 64))
        for column, values in enumerate(group.T):
            draws[:, column] += values[indices].sum(1)
    assert np.all(draws[:, 0] <= draws[:, 2])
    assert (draws[:, 2] > 768).sum() == 6089
    # Zero-based linear percentile index is .05 * 19999 = 999 + 19/20.
    q = np.sort(draws, axis=0)
    low20 = q[999] + 19 * q[1000]
    np.testing.assert_equal(low20, 20 * np.array([-137, 0, 528]))
    den = np.array([total, 2 * total, total])
    print("Paired changes with blank columns from -2 to +2")
    print(table)
    print("Printed, blank and oracle gains in percentage points")
    print("Observed", 100 * numerators.sum(0) / den)
    print("Lower limits", 100 * low20 / (20 * den))


def test_ceiling():
    audit(Path(__file__).with_name("main.npz"))


if __name__ == "__main__":
    test_ceiling()
