"""A Held-out Quiz can't be passed by guessing one letter.

AUTHORING.md (R7, 2026-12-17): only the right interval earns points, and the best score one letter given to every
interval question earns must be at most 35% of the interval points. Keys are read from each master's
`Interval("x", points=n)` declarations.

`NOT_YET_RECALIBRATED` lists the quizzes written before R7. A lesson leaves the list when its quiz is
recalibrated (edges re-placed from its own key runs); the list only shrinks.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MASTERS = sorted(p for p in (ROOT / "infrastructure" / "chapters").rglob("master_*.py") if "my_answers = {" in p.read_text())
INTERVAL = re.compile(r'Interval\(\s*"([a-e])"\s*,\s*(?:points\s*=\s*)?([0-9.]+)')
LIMIT = 0.35

NOT_YET_RECALIBRATED = {
    "master_0_6.py",
    "master_0_7.py",
    "master_10_1.py",
    "master_10_2.py",
    "master_10_3.py",
    "master_11_1.py",
    "master_11_2.py",
    "master_11_3.py",
    "master_11_4.py",
    "master_11_5.py",
    "master_11_6.py",
    "master_12_1.py",
    "master_12_2.py",
    "master_12_3.py",
    "master_12_4.py",
    "master_12_5.py",
    "master_12_7.py",
    "master_13_1.py",
    "master_13_2.py",
    "master_13_4.py",
    "master_13_5.py",
    "master_14_1.py",
    "master_14_5.py",
    "master_15_1.py",
    "master_15_2.py",
    "master_15_4.py",
    "master_15_5.py",
    "master_16_2.py",
    "master_17_1.py",
    "master_18_1.py",
    "master_19_1.py",
    "master_19_2.py",
    "master_19_3.py",
    "master_1_6.py",
    "master_5_1.py",
    "master_5_2.py",
    "master_5_3.py",
    "master_5_5.py",
    "master_5_6.py",
    "master_5_7.py",
    "master_5_8.py",
    "master_5_9.py",
    "master_6_1.py",
    "master_6_2.py",
    "master_6_3.py",
    "master_6_4.py",
    "master_6_5.py",
    "master_7_1.py",
    "master_7_2.py",
    "master_7_3.py",
    "master_7_4.py",
    "master_7_5.py",
    "master_7_6.py",
    "master_8_1.py",
    "master_8_2.py",
    "master_8_3.py",
    "master_8_4.py",
    "master_8_5.py",
    "master_8_6.py",
    "master_8_7.py",
    "master_8_8.py",
    "master_9_1.py",
    "master_9_2.py",
    "master_9_3.py",
    "master_9_5.py",
    "master_9_6.py",
    "master_9_7.py",
}


def same_letter_share(text: str) -> float | None:
    """Best share of interval points that one letter given to every interval question earns (exact credit)."""
    keys = [(key, float(points)) for key, points in INTERVAL.findall(text)]
    if not keys:
        return None
    total = sum(points for _, points in keys)
    return max(sum(points for key, points in keys if key == letter) for letter in "abcde") / total


def test_share_counts_only_exact_matches():
    text = 'Interval("c", points=2) Interval("c", points=1) Interval("b", points=3) Interval("e", points=4)'
    assert same_letter_share(text) == pytest.approx(0.4)  # "e": 4 of 10


@pytest.mark.parametrize("master", MASTERS, ids=lambda p: p.name)
def test_same_letter_baseline_at_most_35_percent(master: Path):
    share = same_letter_share(master.read_text())
    if share is None:
        pytest.skip("no interval questions")
    if master.name in NOT_YET_RECALIBRATED:
        if share <= LIMIT:
            pytest.fail(f"{master.name} now meets the limit ({share:.0%}): remove it from NOT_YET_RECALIBRATED")
        pytest.xfail(f"written before R7: {share:.0%}")
    assert share <= LIMIT, f"one letter earns {share:.0%} of the interval points (limit {LIMIT:.0%}); spread the keys"


def test_the_allow_list_names_real_masters():
    names = {p.name for p in MASTERS}
    assert NOT_YET_RECALIBRATED <= names
