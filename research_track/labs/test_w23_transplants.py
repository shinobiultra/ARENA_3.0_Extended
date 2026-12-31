"""Independent small-panel and scalar-head checks for the W23 transplant exercise."""

from itertools import product

import numpy as np
import pytest

from research_track.labs import w23_transplants as lab


def test_every_feasible_pairing_on_small_panels():
    for n in range(1, 6):
        outcomes = list(product((0, 1), repeat=n))
        observed = {}
        for a, b in product(outcomes, repeat=2):
            pairs = list(zip(a, b, strict=True))
            row = tuple(pairs.count(pair) for pair in [(1, 1), (1, 0), (0, 1), (0, 0)])
            observed.setdefault((sum(a), sum(b)), set()).add(row)
        for (early, full), rows in observed.items():
            np.testing.assert_array_equal(lab.tables(n, early, full), sorted(rows))


def test_same_net_loss_different_switches():
    rows = lab.tables(400, 151, 74)
    assert len(rows) == 75
    np.testing.assert_array_equal(rows[0], [0, 151, 74, 175])
    np.testing.assert_array_equal(rows[-1], [74, 77, 0, 249])
    assert all(lost - gained == 77 for _, lost, gained, _ in rows)
    with pytest.raises(ValueError):
        lab.tables(5, 6, 2)


def test_image_keys_stay_in_the_denominator():
    # Unnormalized weights (1, 2, 4) and (1, 1/2, 1/4) across two image keys and one text key.
    q = np.array([1.0, -1.0])
    got = lab.message(q, np.log([1, 2]), np.log([4]), np.array([7.0]))
    np.testing.assert_allclose(got, [4.0, 1.0])
    moved = lab.message(q, 1000 + np.log([1, 2]), 1000 + np.log([4]), np.array([7.0]))
    np.testing.assert_allclose(moved, got)


def test_two_sites_switch_signs_at_equal_norm():
    q = np.log(3) * np.array([1.0, -1.0])
    kv = np.array([1.0, -1.0])
    aligned = lab.message(q, np.zeros(2), kv, kv)
    reversed_sites = lab.message(q[::-1], np.zeros(2), kv, kv)
    np.testing.assert_allclose(aligned, [0.5, -0.5])
    np.testing.assert_allclose(reversed_sites, -aligned)


def test_proposed_threshold_rounds_up(capsys):
    lab.main()
    output = capsys.readouterr().out
    assert "77/151" in output and "113/400 (28.25%)" in output
