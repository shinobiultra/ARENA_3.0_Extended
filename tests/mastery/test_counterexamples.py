"""Every puzzle has a counterexample close to its start, and the page says what it shows."""

import re
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import comb, cos, radians
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qsl

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub import counterexample_page as board
from mastery_hub import counterexamples as logic
from mastery_hub import read, research
from mastery_hub.counterexamples import BROKEN, HOLDS, PUZZLES, UNTESTED

KEYS = list(PUZZLES)


@cache
def verdicts(key):
    """The verdict on everything the page allows, including settings that aren't valid data."""
    return {state: PUZZLES[key].check(state) for state in PUZZLES[key].states()}


def winners(key):
    return [state for state, status in verdicts(key).items() if status == BROKEN]


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def app(**params):
    page = AppTest.from_file(str(Path(read.__file__)), default_timeout=30)
    page.query_params.update(params)
    return page.run()


def body(page):
    assert not page.exception
    return "\n".join(element.value for element in page.markdown)


def widget(page, key, i):
    kind = page.checkbox if PUZZLES[key].kind == "tick" else page.number_input
    return kind(key=f"{key}_{i}")


def play(page, key, state):
    for i, value in enumerate(state):
        widget(page, key, i).set_value(bool(value) if PUZZLES[key].kind == "tick" else value)
    return page.run()


def answers(right, wrong):
    """A state of the first puzzle with this many right and wrong answers."""
    return (1,) * right + (0,) * (8 - right) + (1,) * wrong + (0,) * (4 - wrong)


# The puzzles themselves, over every state a learner can reach.


@pytest.mark.parametrize(
    ("key", "counts"),
    [
        ("answered", {UNTESTED: 3_183, HOLDS: 11, BROKEN: 902}),
        ("lengths", {UNTESTED: 273_170, HOLDS: 204_597, BROKEN: 53_674}),
        ("orders", {UNTESTED: 3_172, HOLDS: 64, BROKEN: 860}),
        ("shuffle", {UNTESTED: 187, HOLDS: 40, BROKEN: 29}),
        ("common", {UNTESTED: 324, HOLDS: 51, BROKEN: 5}),
    ],
)
def test_the_claim_holds_at_the_start_and_fails_two_changes_away(key, counts):
    puzzle, seen = PUZZLES[key], verdicts(key)
    assert Counter(seen.values()) == counts
    assert seen[puzzle.start] == HOLDS
    assert seen[puzzle.example] == BROKEN
    assert distance(puzzle.start, puzzle.example) == 2
    assert min(distance(puzzle.start, state) for state in winners(key)) == 2
    assert len(puzzle.slots) == len(puzzle.start)


def test_answered_agrees_with_fractions():
    assert len(verdicts("answered")) == 2**12
    for state, status in verdicts("answered").items():
        right, wrong = sum(state[:8]), sum(state[8:])
        if right + wrong == 0 or Fraction(right, right + wrong) < Fraction(8, 10):
            assert status == UNTESTED
        else:
            assert status == (HOLDS if Fraction(right, 12) >= Fraction(8, 12) else BROKEN)


def test_lengths_agrees_with_signs_of_centered_scores():
    # The ratings are evenly spaced in each group, so only the outer two scores decide.
    states = np.array(list(verdicts("lengths")))
    assert len(states) == 9**6
    overall = states @ np.array([-3, -2, -1, 1, 2, 3]) > 0
    positive = (states[:, 2] > states[:, 0]) | (states[:, 5] > states[:, 3])
    expected = np.where(~overall, UNTESTED, np.where(positive, HOLDS, BROKEN))
    assert expected.tolist() == list(verdicts("lengths").values())
    for state in states[::9973]:
        if len(set(state)) > 1:
            ours = logic.correlation(logic.RATINGS, tuple(int(v) for v in state))
            assert ours == pytest.approx(np.corrcoef(logic.RATINGS, state)[0, 1])


def test_orders_agrees_with_reading_the_letters_back():
    meaning = ({"A": "cat", "B": "dog"}, {"A": "dog", "B": "cat"})
    for state, status in verdicts("orders").items():
        named = [
            [letters[reply] for reply in line]
            for letters, line in zip(meaning, logic.replies(state), strict=True)
        ]
        assert logic.animals(state) == named
        right = [[a == b for a, b in zip(line, logic.PHOTOS, strict=True)] for line in named]
        assert tuple(int(v) for order in right for v in order) == state
        flips = [i + 1 for i in range(6) if named[0][i] != named[1][i]]
        assert logic.changed_photos(state) == flips
        if sum(right[0]) != sum(right[1]):
            assert status == UNTESTED
        else:
            assert status == (BROKEN if flips else HOLDS)


def test_shuffle_agrees_with_differences_of_means():
    points = np.array(logic.REQUESTS, dtype=float)
    real = points[:4].mean(0) - points[4:].mean(0)
    assert len(verdicts("shuffle")) == 2**8
    for state, status in verdicts("shuffle").items():
        if sum(state) != 4 or state == logic.TRUE_LABELS:
            assert status == UNTESTED
            continue
        ticked = np.array(state, dtype=bool)
        control = points[ticked].mean(0) - points[~ticked].mean(0)
        c = control @ real / np.linalg.norm(control) / np.linalg.norm(real)
        assert logic.cosine(state) == pytest.approx(c)
        assert abs(abs(c) - 0.9) > 1e-3  # no control sits on the line between the two verdicts
        assert status == (BROKEN if abs(c) >= 0.9 else HOLDS)


def test_common_agrees_with_scoring_a_list_of_scenes():
    for (badges, right), status in verdicts("common").items():
        others = 20 - badges
        if right > others:
            assert status == UNTESTED
            continue
        truth = np.array([True] * badges + [False] * others)
        says = np.array([True] * badges + [False] * right + [True] * (others - right))
        if (truth == says).sum() < 18:
            assert status == UNTESTED
        else:
            assert status == (HOLDS if (~says[~truth]).mean() > 0.5 else BROKEN)


# After a win there is one more challenge, and it can be met.


def test_answered_goal_keeps_the_share_and_halves_the_right_answers():
    met = [state for state in winners("answered") if not logic.answered_goal(state)]
    assert {logic.tally(state) for state in met} == {(4, 1)}
    same = [s for s in winners("answered") if Fraction(sum(s[:8]), sum(s)) == Fraction(8, 10)]
    assert same == met
    assert "half the right answers" in logic.answered_explain(met[0])


def test_lengths_goal_needs_more_than_a_reversed_order():
    met = [state for state in winners("lengths") if not logic.lengths_goal(state)]
    assert len(met) == 154
    assert (3, 3, 3, 7, 7, 7) in met and (3, 2, 1, 9, 8, 7) not in met


def test_orders_goal_is_a_model_that_repeats_one_letter():
    met = [state for state in winners("orders") if not logic.orders_goal(state)]
    assert [logic.replies(state) for state in met] == [["B" * 6] * 2, ["A" * 6] * 2]
    assert all("without looking at a photo" in logic.orders_explain(state) for state in met)


def test_shuffle_goals_lead_to_each_other():
    for state in winners("shuffle"):
        harmful, goal = sum(state[:4]), logic.shuffle_goal(state)
        assert harmful in (0, 1, 3)
        assert (logic.cosine(state) > 0) == (harmful == 3)
        assert ("every label wrong" in goal) == (harmful == 3)
        assert ("three harmful requests in the first group" in goal) == (harmful < 3)
    assert logic.shuffle_check((0, 0, 0, 0, 1, 1, 1, 1)) == BROKEN


def test_common_goals_lead_to_each_other():
    assert winners("common") == [(16, 2), (17, 1), (18, 0), (18, 1), (19, 0)]
    for state in winners("common"):
        assert ("smallest number" in logic.common_goal(state)) == (state[1] == 0)
        assert ("on every scene" in logic.common_goal(state)) == (state[1] > 0)


# The numbers that the texts quote.


def test_answered_text():
    puzzle = PUZZLES["answered"]
    fewest = min(logic.tally(state)[0] for state in winners("answered"))
    assert fewest == 1 and logic.answered_check(answers(1, 0)) == BROKEN
    assert "**One.**" in puzzle.revealed and "8, 4 or 1" in puzzle.prediction
    assert logic.tally(puzzle.start) == logic.YOUNGER


def pooled(scores):
    r = logic.correlation(logic.RATINGS, scores)
    assert r is not None
    return r


def test_lengths_text():
    puzzle = PUZZLES["lengths"]
    falling = [(a, b, c) for a, b, c in product(range(1, 10), repeat=3) if a > b > c]
    best = max(pooled(short + long) for short, long in product(falling, repeat=2))
    assert best == pytest.approx(pooled((3, 2, 1, 9, 8, 7)))
    assert logic.signed(best) == "0.79"
    assert logic.signed(pooled((2, 2, 2, 8, 8, 8))) == "0.93"
    assert logic.signed(pooled((7, 8, 9, 1, 2, 3))) == "−0.79"
    assert "0.79" in puzzle.revealed and "0.93" in puzzle.revealed and "−0.79" in puzzle.answer
    # A positive correlation isn't a correct order. The page must not say that it is.
    state = (2, 5, 4, 6, 9, 8)
    assert logic.lengths_check(state) == HOLDS
    assert logic.lengths_explain(state).count("r = 0.65") == 2 and "0.65" in puzzle.limits
    texts = (puzzle.claim, puzzle.question, puzzle.revealed, puzzle.answer)
    assert not any("rank" in text for text in texts)


def test_orders_text():
    seen, puzzle = verdicts("orders"), PUZZLES["orders"]
    most = {
        k: max(len(logic.changed_photos(s)) for s in seen if sum(s[:6]) == sum(s[6:]) == k)
        for k in range(7)
    }
    assert most == {0: 0, 1: 2, 2: 4, 3: 6, 4: 4, 5: 2, 6: 0}
    assert logic.replies((1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1)) == ["AAAAAA", "AAAAAA"]
    assert logic.animals((1, 1, 1, 0, 0, 0) * 2) == [["cat"] * 6] * 2
    assert "**At most 2:**" in puzzle.revealed and "it can be all 6" in puzzle.revealed
    # Every pattern of ticks is equally likely if the model guesses each letter.
    assert 0.19 < len(winners("orders")) / len(seen) < 0.22 and "1 time in 5" in puzzle.limits


def test_shuffle_text():
    puzzle = PUZZLES["shuffle"]
    four = [state for state in verdicts("shuffle") if sum(state) == 4]
    by_right = {k: [s for s in four if sum(s[:4]) == k] for k in range(5)}
    along = {k: sum(logic.points_along(s) for s in states) for k, states in by_right.items()}
    assert {k: len(states) for k, states in by_right.items()} == {0: 1, 1: 16, 2: 36, 3: 16, 4: 1}
    assert along == {0: 1, 1: 14, 2: 0, 3: 14, 4: 1}
    assert len(winners("shuffle")) == 29 and "29 of 69" in puzzle.revealed
    for row in ("| 3 of 4 | 16 | 14 |", "| 2 of 4 | 36 | 0 |", "| 1 of 4 | 16 | 14, backwards |"):
        assert row in puzzle.revealed
    assert logic.signed(max(abs(logic.cosine(s)) for s in by_right[2])) == "0.70"
    assert cos(radians(26)) < 0.9 < cos(radians(25.8))
    # The answer's swap: 5 takes the place of 3.
    swap = (1, 1, 0, 1, 1, 0, 0, 0)
    size = np.linalg.norm(logic.direction(swap)) / np.linalg.norm(logic.REAL)
    assert 0.4 < size < 0.6 and "5 degrees" in logic.shuffle_explain(swap)


def test_common_text():
    puzzle = PUZZLES["common"]
    assert min(winners("common"))[0] == 16 and "**At least 16.**" in puzzle.revealed
    assert min(b for b, right in winners("common") if not right) == 18
    assert sum(puzzle.start) == 19 and "19 of 20" in puzzle.title


def test_shuffle_says_that_its_points_are_not_typical():
    """Round clouds would let about 10 of the 36 two-and-two controls through, not 0."""
    limits = PUZZLES["shuffle"].limits
    rng, center = np.random.default_rng(0), np.array([4.0, 0.0])
    points = rng.normal(size=(4000, 8, 2))
    points[:, :4] += center
    real = points[:, :4].sum(1) - points[:, 4:].sum(1)
    hits = np.zeros(len(points))
    for a, b in product(combinations(range(4), 2), combinations(range(4, 8), 2)):
        signs = np.full(8, -1.0)
        signs[[*a, *b]] = 1
        control = np.einsum("p,spx->sx", signs, points)
        dot = (control * real).sum(1) / np.linalg.norm(control, axis=1)
        hits += np.abs(dot / np.linalg.norm(real, axis=1)) >= 0.9
    assert 10 < hits.mean() < 10.7 and np.mean(hits == 0) < 0.03
    assert "We chose these eight points" in limits and "about 10 of the 36" in limits
    assert 36 * 4 * 25.84 / 360 == pytest.approx(10.3, abs=0.05)  # random arrows
    left = sum(comb(40, k) ** 2 / comb(80, 40) * abs(2 * k / 40 - 1) for k in range(41))
    assert left == pytest.approx(0.088, abs=0.001) and "about a tenth" in PUZZLES["shuffle"].answer
    assert "One swap" not in limits  # it's the winning move, and the limits aren't folded


# The feedback talks about the learner's own numbers.


@pytest.mark.parametrize(
    ("key", "state", "status", "words"),
    [
        ("answered", answers(7, 1), BROKEN, ["7 of 8", "88%", "8 of 10", "80%", "58%", "67%"]),
        ("answered", answers(4, 1), BROKEN, ["4 of 5", "4 of them right", "33%", "half the right"]),
        ("answered", answers(1, 0), BROKEN, ["1 of 1", "100%", "declines 11", "8%"]),
        ("answered", answers(7, 2), UNTESTED, ["7 of 9", "78%", "back to 80% first"]),
        ("answered", answers(0, 0), UNTESTED, ["declines every question"]),
        ("answered", answers(8, 4), UNTESTED, ["8 of 12", "67%"]),
        ("lengths", (3, 2, 1, 9, 8, 7), BROKEN, ["r = 0.79", "−1.00", "Neither group has"]),
        ("lengths", (2, 2, 2, 8, 8, 8), BROKEN, ["0.93", "undefined", "all three get 2", "tells"]),
        (
            "lengths",
            (2, 2, 2, 6, 7, 8),
            HOLDS,
            ["undefined among the short", "1.00 among the long"],
        ),
        ("lengths", (9, 8, 7, 3, 2, 1), UNTESTED, ["above zero first"]),
        ("lengths", (5,) * 6, UNTESTED, ["every answer 5", "undefined"]),
        ("orders", (1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1), BROKEN, ["all 6 photos", "says A every"]),
        ("orders", (1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0), BROKEN, ["photos 1 and 2", "none is"]),
        ("orders", (1, 1, 1, 0, 0, 0) * 2, HOLDS, ["the same 3 of 6", "says cat every time"]),
        ("orders", (0,) * 12, HOLDS, ["wrong on every photo in both orders"]),
        ("orders", (1,) * 12, HOLDS, ["all 6 photos in both orders"]),
        ("orders", (1,) * 7 + (0,) * 5, UNTESTED, ["6 of 6", "1 of 6"]),
        ("shuffle", (1, 1, 0, 1, 1, 0, 0, 0), BROKEN, ["3 of 4", "1.00", "2 of 8 labels"]),
        ("shuffle", (0, 0, 1, 0, 0, 1, 1, 1), BROKEN, ["1 of 4", "backwards", "6 of 8 labels"]),
        ("shuffle", (0, 0, 0, 0, 1, 1, 1, 1), BROKEN, ["Every label is wrong", "−1.00"]),
        ("shuffle", (0, 1, 0, 1, 1, 0, 0, 1), HOLDS, ["2 of 4", "−0.05", "87 degrees"]),
        ("shuffle", logic.TRUE_LABELS, UNTESTED, ["true labels"]),
        ("shuffle", (1, 1, 1, 1, 1, 0, 0, 0), UNTESTED, ["You ticked 5"]),
        ("shuffle", (0,) * 8, UNTESTED, ["You ticked 0"]),
        ("common", (18, 0), BROKEN, ["0 of 2", "18 of 20 (90%)", "says *badge* on every scene"]),
        ("common", (16, 2), BROKEN, ["2 of 4", "18 of 20", "isn't more than half"]),
        ("common", (10, 9), HOLDS, ["9 of 10", "19 of 20 (95%)"]),
        ("common", (10, 7), UNTESTED, ["17 of 20", "Raise the total first"]),
        ("common", (18, 9), UNTESTED, ["Only 2 scenes have no badge", "get 9 of those"]),
        ("common", (19, 9), UNTESTED, ["Only 1 scene has no badge"]),
    ],
)
def test_feedback_names_what_these_numbers_show(key, state, status, words):
    puzzle = PUZZLES[key]
    assert puzzle.check(state) == status
    for word in words:
        assert word in puzzle.explain(state)


def test_answered_feedback_in_every_state():
    for state, status in verdicts("answered").items():
        words, (right, wrong) = logic.answered_explain(state), logic.tally(state)
        if right + wrong:
            assert f"{right} of {right + wrong} in the older group" in words
        assert ("among all 12 asked" in words) == (status == BROKEN)
        assert ("first." in words or "declines every" in words) == (status == UNTESTED)
        if status == BROKEN:
            assert 12 - right - wrong > 2  # the reason that the feedback gives is always true
            assert (
                f"{12 - right - wrong} questions" in words and f"got {8 - right} of them" in words
            )


def test_lengths_feedback_in_every_state():
    for state, status in verdicts("lengths").items():
        words = logic.lengths_explain(state)
        assert ("first." in words) == (status == UNTESTED)
        assert ("At least one group still has a positive" in words) == (status == HOLDS)
        assert ("Neither group has a positive" in words) == (status == BROKEN)
        assert "rank" not in words and "None" not in words
        if status == UNTESTED:
            continue
        constant = (len(set(state[:3])) == 1) + (len(set(state[3:])) == 1)
        assert words.count("undefined") == constant
        assert "six answers, r = 0.00" not in words  # positive must also look positive
        assert ("only tells long from short" in words) == (constant == 2)


def test_orders_feedback_in_every_state():
    for state, status in verdicts("orders").items():
        words, first, second = logic.orders_explain(state), sum(state[:6]), sum(state[6:])
        if status == UNTESTED:
            assert f"{first} of 6 photos in order 1 and on {second} of 6 in order 2" in words
        elif status == HOLDS:
            assert "same" in words and "But" not in words
        else:
            both = sum(a and b for a, b in zip(state[:6], state[6:], strict=True))
            assert (f"only {both} of 6" if both else "none is right both times") in words
            assert f"right on {first} of 6 photos in each order" in words


def test_shuffle_feedback_in_every_state():
    for state, status in verdicts("shuffle").items():
        words = logic.shuffle_explain(state)
        if sum(state) != 4:
            assert words.startswith(f"You ticked {sum(state)}.")
        assert ("more than 26" in words) == (status == HOLDS)
        if status == HOLDS:
            assert " 26 degrees" not in words  # "26 degrees apart. That's more than 26."


def test_common_feedback_in_every_state():
    for (badges, right), status in verdicts("common").items():
        words = logic.common_explain((badges, right))
        if right > 20 - badges:
            assert words.startswith("Only ") and status == UNTESTED
            continue
        assert f"all {badges} scenes" in words and f"{right} of {20 - badges} without" in words
        assert ("Raise the total first" in words) == (status == UNTESTED)
        assert ("is more than half" in words) == (status == HOLDS)
        assert ("isn't more than half" in words) == (status == BROKEN)


# The pictures, over every state. The browser never sees more than these strings.


@pytest.fixture
def drawn(monkeypatch):
    """Call the drawing code without Streamlit and keep what it would draw."""
    kept = []
    monkeypatch.setattr(board, "st", MagicMock())
    monkeypatch.setattr(board, "picture", lambda *args: kept.append(args))
    return kept


def test_shuffle_words_match_the_arrows(drawn):
    for state in verdicts("shuffle"):
        drawn.clear()
        board.shuffle_picture(state)
        body, _, _, label = drawn[0]
        lines = body.count("<line")
        assert lines == 4 + 3 * (2 if sum(state) == 4 else 1)  # two crosses, then the arrows
        assert ("two arrows" in label) == (sum(state) == 4) == ("one arrow" not in label)
        assert body.count('r="12"') == sum(state)
        if sum(state) != 4:
            assert f"has {sum(state)} of the 4" in label


def test_answered_squares_match_the_ticks(drawn):
    for state in verdicts("answered"):
        drawn.clear()
        board.answered_picture(state)
        body, _, _, label = drawn[0]
        right, wrong = logic.tally(state)
        assert body.count("<rect") == 24
        assert body.count("✓") == 8 + right and body.count("✗") == 2 + wrong
        older = label.split("; ")[1]
        for number, word in ((right, "right"), (wrong, "wrong"), (12 - right - wrong, "declined")):
            assert (f"{number} {word}" in older) == bool(number)


def test_common_squares_match_the_numbers(drawn):
    for badges, right in verdicts("common"):
        drawn.clear()
        board.common_picture((badges, right))
        if right > 20 - badges:
            assert not drawn
            continue
        body, width, height, label = drawn[0]
        assert body.count("✓") == badges + right and body.count("✗") == 20 - badges - right
        assert f"With a badge: {badges} right" in label
        for x, y in re.findall(r'<rect x="(\d+)" y="(\d+)"', body):
            assert int(x) + 23 <= width and int(y) + 23 <= height


def test_lengths_lines_stay_between_the_lowest_and_highest_score(drawn):
    tops, bottoms = 232 - 21 * 9, 232 - 21 * 1
    states = [(9, 9, 9, 1, 1, 1), (1, 1, 1, 9, 9, 9), *list(verdicts("lengths"))[::4999]]
    for state in states:
        drawn.clear()
        board.lengths_picture(state)
        dashed = re.findall(
            r'<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)"[^>]*dash', drawn[0][0]
        )
        assert len(dashed) == 1
        x1, y1, x2, y2 = map(float, dashed[0])
        assert x1 < x2 and all(tops - 0.1 <= y <= bottoms + 0.1 for y in (y1, y2))


# The page.


@pytest.mark.parametrize("key", KEYS)
def test_page_asks_first_and_folds_every_answer(key):
    puzzle, page = PUZZLES[key], app(puzzle=key)
    text = body(page)
    rule = "Keep the first sentence of the claim true and make the second one false."
    assert text.index(rule) < text.index(puzzle.claim) < text.index("Make a prediction first")
    assert text.index("Make a prediction first") < text.index(puzzle.revealed)
    assert "*counterexample*" in text and page.title[0].value == puzzle.title
    labels = [e.label for e in page.expander]
    tables = {"The eight points as numbers", "The same as a table"}
    assert [n for n in labels if n not in tables] == [
        "Hint",
        "One counterexample",
        "Check your prediction",
        "Answer",
    ]
    assert not any(e.proto.expanded for e in page.expander)
    folded = "\n".join(m.value for e in page.expander for m in e.markdown)
    for secret in (puzzle.hint, puzzle.revealed, puzzle.answer, puzzle.explain(puzzle.example)):
        assert secret in folded and text.count(secret) == 1
    assert puzzle.question in text and puzzle.question not in folded
    assert [m.value for m in page.info] == [
        f"**These numbers agree with the claim.** {puzzle.explain(puzzle.start)}"
    ]
    assert not page.success and not page.warning
    assert "One more, if you like" not in text


@pytest.mark.parametrize("key", KEYS)
def test_a_win_is_named_and_start_again_restores_the_numbers(key):
    puzzle, page = PUZZLES[key], app(puzzle=key)
    play(page, key, puzzle.example)
    assert not page.exception and not page.info
    assert [m.value for m in page.success] == [
        (
            f"**You broke the claim.** This is a counterexample. {puzzle.explain(puzzle.example)}"
            f"\n\n**One more, if you like:** {puzzle.goal(puzzle.example)}"
        )
    ]
    # Only the numbers on the board exist, and a new visit starts from the beginning.
    kept = set(page.session_state._state.filtered_state)
    assert kept == {f"{key}_{i}" for i in range(len(puzzle.start))}
    assert not page.text_input and not page.text_area and not page.get("download_button")
    page.button[0].click().run()
    assert tuple(int(widget(page, key, i).value) for i in range(len(puzzle.start))) == puzzle.start
    assert page.info and not page.success
    assert app(puzzle=key).info


def test_the_second_rate_waits_for_a_win():
    page = app(puzzle="answered")
    name = "| Right among all asked |"
    assert "| Right among the answered |" in body(page) and name not in body(page)
    assert name not in body(play(page, "answered", answers(7, 2)))
    assert f"{name} 67% | 58% |" in body(play(page, "answered", answers(7, 1)))


def test_replies_show_the_animal_beside_the_letter():
    text = body(app(puzzle="orders"))
    assert "Animal changed?" in text
    text = text.replace(board.NARROW, " ")
    assert "| 1 cat | A · cat ✓ | B · cat ✓ | no |" in text
    assert "| 3 cat | B · dog ✗ | A · dog ✗ | no |" in text
    # Photos 2 and 5 change their animal in the worked counterexample, and only those.
    text = body(play(app(puzzle="orders"), "orders", PUZZLES["orders"].example))
    rows = re.findall(r"(?m)^\| (\d) (?:cat|dog) \|.*\| (\S+) \|$", text)
    assert rows == [(str(i), "**yes**" if i in (2, 5) else "no") for i in range(1, 7)]


@pytest.mark.parametrize("key", ["answered", "lengths", "shuffle", "common"])
def test_pictures_have_words_and_use_an_element_that_draws_them(key):
    page = app(puzzle=key)
    pictures = [m.value for m in page.markdown if m.value.startswith("<svg")]
    assert len(pictures) == 1
    assert 'role="img" aria-label="' in pictures[0]
    assert not page.get("html")  # st.html removes <svg> and says nothing


def slug(heading):
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


@pytest.mark.parametrize("key", KEYS)
def test_links_reach_the_exact_exercise(key):
    puzzle, page = PUZZLES[key], app(puzzle=key)
    for week in puzzle.weeks:  # the sidebar links to the first puzzle on every week
        assert f'href="?puzzle={key}" target="_self">Five-minute puzzle · ' in body(app(week=week))
    lessons = read.inventory(read.ROOT)
    for _, _, url in puzzle.links:
        address, _, heading = url.removeprefix("?").partition("#")
        query = dict(parse_qsl(address))
        if "week" in query:
            assert research.selected(query), url
            week, name = query["week"], query["guide"]
            if name in research.GUIDES:
                doc = research.ROOT / research.GUIDES[name]
            else:
                doc = {"block": research.block_guide, "exercise": research.exercise_guide}[name](
                    week
                )
            assert doc is not None
            text = doc.read_text(encoding="utf-8")
        else:
            row, part, problem = read.resolve_route(query, lessons)
            assert row and row["number"] == query["section"] and problem is None, url
            text = str(read.parts(row["page"])[part])
        assert heading in [slug(h) for h in re.findall(r"(?m)^#{1,6} (.+)$", text)], url
        assert url.replace("&", "&amp;") in body(page)


def test_puzzles_form_a_ring():
    text = {key: body(app(puzzle=key)) for key in KEYS}
    for key, following in zip(KEYS, KEYS[1:] + KEYS[:1], strict=True):
        assert f'<a href="?puzzle={following}" target="_self">Next puzzle: ' in text[key]


@pytest.mark.parametrize("bad", ["", "nope", "../answered", ["answered", "orders"]])
def test_a_bad_puzzle_name_offers_them_all(bad):
    page = app(puzzle=bad)
    text = body(page)
    assert "Choose one of these puzzles" in page.info[0].value
    assert all(f'href="?puzzle={key}"' in text for key in KEYS)


def test_texts_are_plain():
    for puzzle in PUZZLES.values():
        texts = (puzzle.title, puzzle.story, puzzle.claim, puzzle.prediction, puzzle.hint)
        texts += (puzzle.revealed, puzzle.question, puzzle.answer, puzzle.limits)
        for text in (*texts, *(link[0] for link in puzzle.links)):
            assert "—" not in text and "confidence" not in text.lower()
        assert len(re.findall(r"[.?!]( |$)", puzzle.claim)) == 2  # the rule needs two sentences
