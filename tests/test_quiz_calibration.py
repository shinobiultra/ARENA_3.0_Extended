"""A Held-out Quiz can't be passed by guessing one letter.

AUTHORING.md (R7, 2026-12-17): only the right interval earns points, and the best score one letter given to every
interval question earns must be at most 35% of the interval points. Keys are read from each master's
`Interval("x", points=n)` declarations.

`NOT_YET_RECALIBRATED` lists the quizzes written before R7. A lesson leaves the list when its quiz is
recalibrated (edges re-placed from its own key runs); the list only shrinks.
"""

import ast
from pathlib import Path

import pytest

from infrastructure.extension.learner.quiz import Interval

ROOT = Path(__file__).resolve().parents[1]
MASTERS = sorted(
    p
    for p in (ROOT / "infrastructure" / "chapters").rglob("master_*.py")
    if "my_answers" in p.read_text()
)
LIMIT = 0.35

NOT_YET_RECALIBRATED = {
    "master_10_3.py",
    "master_11_1.py",
    "master_11_4.py",
    "master_12_1.py",
    "master_12_2.py",
    "master_12_3.py",
    "master_12_4.py",
    "master_13_5.py",
    "master_5_8.py",
    "master_6_2.py",
    "master_6_3.py",
    "master_9_1.py",
}


def same_letter_share(text: str) -> float | None:
    """Best share of interval points that one letter given to every interval question earns (exact credit)."""
    # Read only declarations inside Quiz(...). Examples in markdown and comments
    # must not count, and changing quote style must not make a question disappear.
    (quiz,) = [
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Quiz"
    ]
    totals: dict[str, float] = {}
    for node in ast.walk(quiz):
        if not isinstance(node, ast.Call) or ast.unparse(node.func) != "Interval":
            continue
        args = [ast.literal_eval(arg) for arg in node.args]
        kwargs = {}
        for keyword in node.keywords:
            assert keyword.arg is not None
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
        question = Interval(*args, **kwargs)
        totals[question.key] = totals.get(question.key, 0) + question.points
    if not totals:
        return None
    return max(totals.values()) / sum(totals.values())


def test_share_counts_only_exact_matches():
    text = '''
# Interval("a", points=100)
quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("c", 1),
    "Q3": Interval(key="b", points=3),
    "Q4": Interval('e', points=4),
})
'''
    assert same_letter_share(text) == pytest.approx(0.4)  # "e": 4 of 10


@pytest.mark.parametrize("master", MASTERS, ids=lambda p: p.name)
def test_same_letter_baseline_at_most_35_percent(master: Path):
    share = same_letter_share(master.read_text())
    if share is None:
        pytest.skip("no interval questions")
    if master.name in NOT_YET_RECALIBRATED:
        if share <= LIMIT:
            pytest.fail(
                f"{master.name} now meets the limit ({share:.0%}): remove it from NOT_YET_RECALIBRATED"
            )
        pytest.xfail(f"written before R7: {share:.0%}")
    assert share <= LIMIT, (
        f"one letter earns {share:.0%} of the interval points (limit {LIMIT:.0%}); spread the keys"
    )


def test_the_allow_list_names_real_masters():
    names = {p.name for p in MASTERS}
    assert NOT_YET_RECALIBRATED <= names
