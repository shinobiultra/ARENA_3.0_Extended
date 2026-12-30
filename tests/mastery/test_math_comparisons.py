"""Cross-check the small examples in the two university course comparisons."""

import re
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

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
    assert len(items) == 2
    public = public_cards(load())
    assert all(public[key] == row for key, row in items.items())
    for week, subject, answer, url in [
        ("W18", "partner", "95/100", "https://ocw.mit.edu/courses/6-042j-"),
        ("W56", "bill", "0.03125", "https://online.stat.psu.edu/stat504/Lesson11"),
    ]:
        (card,) = search(items, week, "Course comparison", subject)
        assert card.weeks == (week,)
        assert not search(items, None, None, answer)
        assert all(answer not in label for label, _ in card.steps)
        assert answer in "".join(text for _, text in card.steps)
        assert url in card.steps[-1][1]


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
