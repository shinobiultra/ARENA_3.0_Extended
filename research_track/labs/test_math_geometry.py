"""Oracles for the spectral drawing and derivative matching workshops."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from research_track.labs import math_geometry as geometry


def test_cycle_projection_and_unseen_chord():
    eye = np.eye(6)
    train = (eye + np.roll(eye, 1, axis=1)) / 2
    probes = np.vstack((train[[5, 1, 2]], 0.1 * eye[0] + 0.9 * eye[3]))
    order = np.array([3, 0, 2, 1, 4, 5])
    grouped, shuffled = geometry.pool_codes(train, probes, order)
    angles = np.arange(6) * np.pi / 3
    projector = np.cos(angles[:, None] - angles) / 3
    wrong = projector[np.ix_(order, order)]
    np.testing.assert_allclose(grouped @ grouped.T, probes @ projector @ probes.T, atol=1e-12)
    np.testing.assert_allclose(shuffled @ shuffled.T, probes @ wrong @ probes.T, atol=1e-12)
    for coords, expected in ((probes, [1, 1]), (grouped, [0.75, 1])):
        np.testing.assert_allclose(np.square(coords[0] - coords[1:3]).sum(axis=1), expected)


def test_graph_uses_counts_and_individual_eigenvectors():
    # Incidence SVD is independent of the co-firing matrix construction.
    eye = np.eye(6)
    edges = np.roll(eye, 1, axis=1)
    counts = [1, 5, 3, 7, 5, 9]
    weighted = np.repeat(eye + edges, counts, axis=0) * np.arange(1, 7)
    plane = geometry.graph_plane(weighted / weighted.sum(axis=1, keepdims=True))
    incidence = np.repeat(eye - edges, counts, axis=0)
    _, singular, vt = np.linalg.svd(incidence, full_matrices=False)
    reference = vt[-3:-1].T
    np.testing.assert_allclose(plane @ plane.T, reference @ reference.T, atol=1e-12)
    np.testing.assert_allclose(
        incidence.T @ incidence @ plane, plane * singular[-2:-4:-1] ** 2, atol=1e-12
    )


def test_plane_rejects_disconnection_and_boundary_ties_but_keeps_small_resolved_gaps():
    eye = np.eye(6)
    disconnected = (eye + np.roll(eye, 1, axis=1))[[0, 1, 3, 4]] / 2
    complete = np.array([(a + b) / 2 for a, b in combinations(eye, 2)])
    for train in (disconnected, complete, eye[:, :3]):
        with pytest.raises(ValueError):
            geometry.graph_plane(train)
    eye = np.eye(64)
    plane = geometry.graph_plane((eye + np.roll(eye, 1, axis=1)) / 2)
    theta = np.arange(64) * (2 * np.pi / 64)
    np.testing.assert_allclose(plane @ plane.T, np.cos(theta[:, None] - theta) / 32, atol=1e-12)


def test_wraparound_fractional_ties_and_changed_nuisance_draws():
    theta = np.deg2rad(np.r_[geometry.BANK, geometry.QUERY])
    ideal = np.column_stack((np.cos(theta), np.sin(theta)))
    np.testing.assert_array_equal(geometry.ring_credit(ideal), np.ones(120))
    np.testing.assert_allclose(geometry.ring_credit(np.zeros_like(ideal)), 1 / 12)
    # The nearest row is correct. Two rows tie for second and just one is correct.
    coords = np.full((len(theta), 1), 5.0)
    coords[[0, -1]] = 0
    coords[[1, 23]] = 1
    assert geometry.ring_credit(coords)[-1] == pytest.approx(0.75)
    for clean, weak, strong in zip(
        *(geometry.ring_data(16, scale) for scale in (0, 0.20, 0.85)), strict=True
    ):
        np.testing.assert_array_equal(weak[:, :2], strong[:, :2])
        np.testing.assert_allclose((weak - clean) * 0.85, (strong - clean) * 0.20, atol=1e-14)


def test_raw_and_pooled_codes_share_a_miss_that_input_pca_avoids():
    rows = geometry.ring_readouts()
    codes = rows["Two atoms"]
    np.testing.assert_array_equal((codes > 0).sum(axis=1), np.full(144, 2))
    np.testing.assert_allclose(codes.sum(axis=1), 1.0)
    for method in ("Two atoms", "Graph", "Input PCA"):
        x = rows[method]
        distances = np.linalg.norm(x[:24] - x[-1], axis=1)
        pair = set(geometry.BANK[distances.argsort()[:2]])
        assert pair == ({0, 345} if method == "Input PCA" else {0, 15})
    strong = geometry.ring_demo(seed=16, nuisance=0.85)
    assert strong["Input PCA"][0] < strong["Graph"][0] < strong["Two atoms"][0]


def test_net_gain_of_one_neighbor_hides_changes_in_both_directions():
    rows = geometry.ring_readouts()
    graph = 2 * geometry.ring_credit(rows["Graph"])
    raw = 2 * geometry.ring_credit(rows["Two atoms"])
    assert (graph.sum(), raw.sum()) == (197, 196)
    assert np.count_nonzero(graph > raw) == 9
    assert np.count_nonzero(graph < raw) == 8


def test_changed_inputs_reject_negative_counts_scales_and_penalties():
    with pytest.raises(ValueError, match="scale"):
        geometry.ring_data(16, -0.85)
    with pytest.raises(ValueError, match="copies"):
        geometry.slope_inputs(-1)
    for cost, eta in ((-1, 0), (0, -1)):
        with pytest.raises(ValueError, match="penalties"):
            geometry.slope_case(2, cost=cost, eta=eta)


def test_gate_cost_and_slope_penalty_against_minimized_objective():
    for m in (0, 1, 2, 5, 8):
        for cost in (0.0, 1 / 20, 1 / 16):
            for eta in (0.0, 1 / 16, 0.25):
                name, observed = geometry.slope_case(m, cost, eta)
                c = (m + eta) / (m + 3 * eta) if m or eta else 0
                gap = 0.25 - (1 + 2 * m) * cost + 6 * eta * c
                if gap < -1e-12:
                    assert name == "shared"
                    expected = (
                        gap,
                        17 * c / 16,
                        17 * c / 16,
                        3 * (c - 1) ** 2,
                        3 * (c - 1) ** 2 + 6 * c**2,
                    )
                else:
                    assert name == "coordinate"
                    expected = (gap, 1, 17 / 16, 0, 0)
                np.testing.assert_allclose(observed, expected, atol=1e-12)


def test_tie_policy_minimum_norm_and_refitting_the_decoder():
    for delta, winner in [(0, "coordinate"), (5e-13, "coordinate"), (5e-10, "shared")]:
        name, values = geometry.slope_case(3, cost=(0.25 + delta) / 7)
        assert name == winner
        assert values[0] == pytest.approx(-delta, abs=1e-14)
    for shared in (False, True):
        w, b = geometry.gate_bank(shared)
        d, _, _ = geometry.fit_bank(geometry.slope_inputs(0), w, b, 0, 0)
        np.testing.assert_allclose(d[-1], 0, atol=1e-12)
    d, j, loss = geometry.fit_bank(
        geometry.slope_inputs(3), *geometry.gate_bank(True), 1 / 16, 1 / 16
    )
    np.testing.assert_allclose(d, np.vstack((8 * np.eye(3) / 3, np.eye(3), np.full(3, 49 / 51))))
    np.testing.assert_allclose(j, 49 / 51)
    assert loss == pytest.approx(13 / 16 + 49 / 136)


@pytest.mark.parametrize("shared", [False, True])
def test_local_jacobian_orientation_on_asymmetric_data(shared):
    x = np.vstack((geometry.slope_inputs(3), [1.0, 0.75, 0.9]))
    w, b = geometry.gate_bank(shared)
    d, jacobian, _ = geometry.fit_bank(x, w, b, 1 / 16, 1 / 16)
    p = np.ones(3)
    h = 1 / 16
    plus = (p + h * np.eye(3)) @ w.T + b
    minus = (p - h * np.eye(3)) @ w.T + b
    for nearby in (plus, minus):
        assert np.all(nearby != 0)
        assert np.all((nearby > 0) == (w @ p + b > 0))
    numerical = (np.maximum(plus, 0) @ d - np.maximum(minus, 0) @ d).T / (2 * h)
    if shared:
        assert not np.allclose(numerical, numerical.T)
    np.testing.assert_allclose(jacobian, numerical, atol=1e-12)


@pytest.mark.parametrize(
    ("command", "baseline", "changed"),
    [
        ("ring", geometry.ring_demo, geometry.ring_stress_demo),
        ("slopes", geometry.slopes_demo, geometry.penalty_demo),
    ],
)
def test_workshop_reveals_match_every_label_and_measurement(command, baseline, changed):
    guide = Path(geometry.__file__).parents[1] / "guides/math_studio.md"
    section = (
        guide.read_text(encoding="utf-8").split(f'<a id="{command}"></a>')[1].split('<a id="')[0]
    )
    intro, first, second = section.split("<details>")
    assert intro.index("Make a prediction first") < intro.index("raise NotImplementedError")
    assert intro.index("raise NotImplementedError") < intro.index(f"math_studio {command}")
    assert "Make a prediction first" in first.split("</details>")[1]
    for answer, run in ((first, baseline), (second, changed)):
        table = [
            line for line in answer.split("</details>")[0].splitlines() if line.startswith("|")
        ]
        for row, (label, values) in zip(table[2:], run().items(), strict=True):
            fields = row.replace("−", "-").split("|")[1:-1]
            assert fields[0].strip() == label
            assert [v.strip() for v in fields[1:]] == [f"{v:.5f}" for v in values]
