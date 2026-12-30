"""Cross-check the small examples in the university course comparisons."""

import re
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from research_track.course import load
from research_track.library import Card, public_cards, search
from research_track.math_comparisons import cards

pytestmark = pytest.mark.cpu


def run_example(card: Card) -> dict:
    blocks = re.findall(
        r"```python\n(.*?)\n```", "\n".join(text for _, text in card.steps), re.DOTALL
    )
    assert len(blocks) == 1
    namespace = {}
    # Execute only the fixed, repository-authored snippet. No learner or local-library inputs.
    exec(compile(blocks[0], card.key, "exec"), namespace)  # noqa: S102
    return namespace


def test_prompts_leave_the_calculations_and_sources_for_the_reveals():
    items = {card.key: card for card in cards()}
    assert len(items) == 3
    public = public_cards(load())
    assert all(public[key] == row for key, row in items.items())
    for week, subject, answer, url in [
        ("W14", "probe", "0.09991", "https://web.stanford.edu/class/ee392o/alt_proj.pdf#page=1"),
        ("W18", "partner", "95/100", "https://ocw.mit.edu/courses/6-042j-"),
        ("W56", "bill", "0.03125", "https://online.stat.psu.edu/stat504/Lesson11"),
    ]:
        (card,) = search(items, week, "Course comparison", subject)
        assert card.weeks == (week,)
        assert not search(items, None, None, answer)
        assert all(answer not in label for label, _ in card.steps)
        assert answer in "".join(text for _, text in card.steps)
        assert url in card.steps[-1][1]


def test_student_projection_checks_and_order():
    card = next(card for card in cards() if "W14" in card.weeks)
    env = run_example(card)
    (starter,) = re.findall(r"```python\n(.*?)\n```", card.prompt, re.DOTALL)
    # Run the published student checks against the worked implementation.
    checks = starter.split("    raise NotImplementedError()\n")[1]
    exec(compile(checks, card.key, "exec"), env)  # noqa: S102
    compare = env["compare"]
    h, a, side = env["h"], env["a"], env["side"]
    b = a + side
    for left, right, expected in ((a, b, [-0.5, 0.5, 2]), (b, a, [0, 0, 2])):
        x, joint = compare(h, left, right, 1)
        np.testing.assert_allclose(x, expected, atol=1e-12)
        np.testing.assert_allclose(joint, [0, 0, 2], atol=1e-12)
    x, _ = compare(h - side, b, a, 1)
    np.testing.assert_allclose(x, [0, -0.5, 2], atol=1e-12)


def test_projections_with_tilted_scaled_and_dependent_directions():
    compare = run_example(next(card for card in cards() if "W14" in card.weeks))["compare"]
    h = np.array([3, -5, 2])
    a, b = np.array([1, 2, -1]), np.array([2, 0, 1])
    # A joint edit in 3D leaves the line perpendicular to both directions.
    u = np.cross(a, b)
    joint = u * ((u @ h) / (u @ u))
    pa, pb = (np.eye(3) - np.outer(v, v) / (v @ v) for v in (a, b))
    for k in (0, 1, 5):
        x, actual_joint = compare(h, -2 * a, 7 * b, k)
        np.testing.assert_allclose(x, np.linalg.matrix_power(pb @ pa, k) @ h, atol=1e-12)
        np.testing.assert_allclose(actual_joint, joint, atol=1e-12)
    for state in compare(h, a, -5 * a, 2):
        np.testing.assert_allclose(state, pa @ h, atol=1e-12)
    np.testing.assert_array_equal(h, [3, -5, 2])


def test_first_cycles_use_normalized_scores_and_distance_to_joint_solution():
    env = run_example(next(card for card in cards() if "W14" in card.weeks))
    h, a, side = env["h"], env["a"], env["side"]
    first_cycles = env["first_cycles"]
    assert first_cycles(h, a, a) == (1, 1)
    for m, expected in ((1, (4, 4)), (10, (1, 232))):
        b = m * a + side
        assert first_cycles(h, a, b) == expected
        assert first_cycles(h, 6 * a, -3 * b) == expected
        # Compare squared distances exactly with 0.1², including the preceding cycle.
        ratio = Fraction(m * m, 1 + m * m)
        for stop, divisor in zip(expected, (1 + m * m, 1), strict=True):
            assert ratio ** (2 * stop - 1) / divisor < Fraction(1, 100)
            if stop > 1:
                assert ratio ** (2 * stop - 3) / divisor >= Fraction(1, 100)
    # Reverse the order on a new state. At cycle 3 y = 1/8, so the first
    # normalized score passes at 1/(8 sqrt(2)) while the distance still fails.
    assert first_cycles(h - a, 0.01 * (a + side), a) == (3, 4)


def test_matching_limit_by_subset_shortfall_and_frozen_firing_coverage():
    card = next(card for card in cards() if "W18" in card.weeks)
    env = run_example(card)
    table = re.findall(r"^\| [A-E] \| (\w), (\w) \| (\w), (\w) \|$", card.prompt, re.MULTILINE)
    first = tuple(a + b for a, b, _, _ in table)
    second = tuple(c + d for _, _, c, d in table)
    assert first == env["original"] and second == env["control"]
    assert Counter("".join(first)) == Counter("".join(second))

    # Independently bound all matchings by every subset's shortage of partners.
    for rows, size in [(first, 4), (second, 5)]:
        shortfall = max(
            k - len(set("".join(subset)))
            for k in range(len(rows) + 1)
            for subset in combinations(rows, k)
        )
        assert len(rows) - shortfall == size
        n, _, assignment = env["choose"](rows, env["calibration"])
        assert n == size == len(set(assignment) - {"-"})
        assert all(link in row + "-" for link, row in zip(assignment, rows, strict=True))

    assert env["frozen"].index("-") == 2
    assert env["covered"] == 95
    assert sum(env["fresh"]) - env["fresh"][2] == 60
    assert env["choose"](first, env["fresh"])[1] == 95


def test_bill_pairing_changes_evidence_at_identical_margins():
    card = next(card for card in cards() if "W56" in card.weeks)
    env = run_example(card)
    rows = re.findall(r"^\| [AB] \| `([01 ]+)` \| `([01 ]+)` \|$", card.prompt, re.MULTILINE)
    records = [(a.replace(" ", ""), b.replace(" ", "")) for a, b in rows]
    assert tuple(bits[2] for bits in records[1]) == ("1", "0")  # Third bill in B
    for (before, after), expected in zip(
        records, (Fraction(1, 32), Fraction(1471, 8192)), strict=True
    ):
        assert before.count("1") == 6 and after.count("1") == 12
        pairs = Counter(zip(before, after, strict=True))
        assert env["exact"](pairs["0", "1"], pairs["1", "0"]) == expected


def test_two_sided_probabilities_by_enumerating_fair_directions():
    exact = run_example(next(card for card in cards() if "W56" in card.weeks))["exact"]
    for d in range(15):
        imbalances = Counter(abs(sum(flips)) for flips in product((-1, 1), repeat=d))
        for repairs in range(d + 1):
            losses = d - repairs
            extreme = sum(n for gap, n in imbalances.items() if gap >= abs(repairs - losses))
            assert exact(repairs, losses) == Fraction(extreme, 2**d)
    assert exact(5, 0) == Fraction(1, 16)
    assert exact(10, 0) == Fraction(1, 512)
