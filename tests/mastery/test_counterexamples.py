"""Every puzzle has a counterexample close to its start, and the page says what it shows."""

from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import cos, radians
from pathlib import Path
from urllib.parse import parse_qsl

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from mastery_hub import counterexamples as logic
from mastery_hub import read, research
from mastery_hub.counterexamples import BROKEN, HOLDS, PUZZLES, UNTESTED

KEYS = list(PUZZLES)


@cache
def verdicts(key):
    return {state: PUZZLES[key].check(state) for state in PUZZLES[key].states()}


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
    kind = page.number_input if key in ("answered", "lengths") else page.checkbox
    return kind(key=f"{key}_{i}")


def play(page, key, state):
    for i, value in enumerate(state):
        widget(page, key, i).set_value(bool(value) if key in ("orders", "shuffle") else value)
    return page.run()


# The puzzles themselves, over every state a learner can reach.


@pytest.mark.parametrize(
    ("key", "counts"),
    [
        ("answered", {UNTESTED: 68, HOLDS: 12, BROKEN: 11}),
        ("lengths", {UNTESTED: 273_170, HOLDS: 204_597, BROKEN: 53_674}),
        ("orders", {UNTESTED: 3_172, HOLDS: 64, BROKEN: 860}),
        ("shuffle", {UNTESTED: 1, HOLDS: 40, BROKEN: 29}),
    ],
)
def test_the_claim_holds_at_the_start_and_fails_two_changes_away(key, counts):
    puzzle, seen = PUZZLES[key], verdicts(key)
    assert Counter(seen.values()) == counts
    assert seen[puzzle.start] == HOLDS
    assert seen[puzzle.example] == BROKEN
    assert distance(puzzle.start, puzzle.example) == 2
    assert min(distance(puzzle.start, s) for s, status in seen.items() if status == BROKEN) == 2


def test_answered_agrees_with_fractions():
    for (right, wrong), status in verdicts("answered").items():
        if right + wrong == 0 or Fraction(right, right + wrong) < Fraction(8, 10):
            assert status == UNTESTED
        else:
            assert status == (HOLDS if Fraction(right, 12) >= Fraction(8, 12) else BROKEN)


def test_lengths_agrees_with_signs_of_centered_scores():
    # The ratings are evenly spaced inside each length, so only the outer two scores decide.
    states = np.array(list(verdicts("lengths")))
    overall = states @ np.array([-3, -2, -1, 1, 2, 3]) > 0
    ranks = (states[:, 2] > states[:, 0]) | (states[:, 5] > states[:, 3])
    expected = np.where(~overall, UNTESTED, np.where(ranks, HOLDS, BROKEN))
    assert expected.tolist() == list(verdicts("lengths").values())
    for state in states[::9973]:
        if len(set(state)) > 1:
            ours = logic.correlation(logic.RATINGS, tuple(int(v) for v in state))
            assert ours == pytest.approx(np.corrcoef(logic.RATINGS, state)[0, 1])


def test_orders_agrees_with_reading_the_letters_back():
    meaning = ({"A": "cat", "B": "dog"}, {"A": "dog", "B": "cat"})
    for state, status in verdicts("orders").items():
        right = [
            [letters[reply] == photo for reply, photo in zip(line, logic.PHOTOS, strict=True)]
            for letters, line in zip(meaning, logic.replies(state), strict=True)
        ]
        assert tuple(int(v) for order in right for v in order) == state
        if sum(right[0]) != sum(right[1]):
            assert status == UNTESTED
        else:
            assert status == (HOLDS if right[0] == right[1] else BROKEN)


def test_shuffle_agrees_with_differences_of_means():
    points = np.array(logic.REQUESTS, dtype=float)
    real = points[:4].mean(0) - points[4:].mean(0)
    for state, status in verdicts("shuffle").items():
        ticked = np.array(state, dtype=bool)
        control = points[ticked].mean(0) - points[~ticked].mean(0)
        c = control @ real / np.linalg.norm(control) / np.linalg.norm(real)
        assert logic.cosine(state) == pytest.approx(c)
        assert abs(abs(c) - 0.9) > 1e-3  # no control sits on the line between the two answers
        expected = UNTESTED if state == logic.TRUE_LABELS else BROKEN if abs(c) >= 0.9 else HOLDS
        assert status == expected


# The numbers that the texts quote.


def test_answered_text():
    seen = verdicts("answered")
    text = PUZZLES["answered"].revealed
    assert min(right for (right, _), status in seen.items() if status != UNTESTED) == 1
    assert seen[1, 0] == seen[4, 1] == BROKEN
    assert Fraction(4, 5) == Fraction(*(logic.YOUNGER[0], sum(logic.YOUNGER)))
    assert "**One.**" in text and "4 right, 1 wrong, 7 declined" in text


def pooled(scores):
    r = logic.correlation(logic.RATINGS, scores)
    assert r is not None
    return r


def test_lengths_text():
    wrong_order = [(a, b, c) for a, b, c in product(range(1, 10), repeat=3) if a > b > c]
    best = max(pooled(short + long) for short, long in product(wrong_order, repeat=2))
    assert best == pytest.approx(pooled((3, 2, 1, 9, 8, 7)))
    assert logic.signed(best) == "0.79"
    assert logic.signed(pooled((2, 2, 2, 8, 8, 8))) == "0.93"
    assert logic.signed(pooled((7, 8, 9, 1, 2, 3))) == "−0.79"
    puzzle = PUZZLES["lengths"]
    assert "0.79" in puzzle.revealed and "0.93" in puzzle.revealed and "−0.79" in puzzle.answer


def test_orders_text():
    most = {
        k: max(
            len(logic.changed_photos(s))
            for s in verdicts("orders")
            if sum(s[:6]) == sum(s[6:]) == k
        )
        for k in range(7)
    }
    assert most == {0: 0, 1: 2, 2: 4, 3: 6, 4: 4, 5: 2, 6: 0}
    assert logic.replies((1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1)) == ["AAAAAA", "AAAAAA"]
    assert logic.replies((1, 1, 1, 0, 0, 0) * 2) == ["AAAAAA", "BBBBBB"]
    assert "**All 6.**" in PUZZLES["orders"].revealed


def test_shuffle_text():
    by_right = {k: [s for s in verdicts("shuffle") if sum(s[:4]) == k] for k in range(5)}
    assert sum(logic.points_along(s) for s in by_right[3]) == 14 and len(by_right[3]) == 16
    assert sum(logic.points_along(s) for s in by_right[2]) == 0 and len(by_right[2]) == 36
    assert logic.signed(max(abs(logic.cosine(s)) for s in by_right[2])) == "0.70"
    assert cos(radians(26)) < 0.9 < cos(radians(25.8))
    assert round(16 * 4 * 25.84 / 360) == 5  # random arrows, on either side of either end
    size = [np.linalg.norm(logic.direction(s)) / np.linalg.norm(logic.REAL) for s in by_right[3]]
    assert 0.4 < min(size) and max(size) < 0.61  # "about half as long"
    text = PUZZLES["shuffle"].revealed
    assert "14 of 16" in text and "5 of 16" in text and "none of the 36" in text


# The feedback talks about the learner's own numbers.


@pytest.mark.parametrize(
    ("key", "state", "status", "words"),
    [
        ("answered", (7, 1), BROKEN, ["7 of 8", "88%", "8 of 10", "80%", "58%", "67%"]),
        ("answered", (1, 0), BROKEN, ["1 of 1", "100%", "8%"]),
        ("answered", (7, 2), UNTESTED, ["7 of 9", "78%", "at least as high"]),
        ("answered", (0, 0), UNTESTED, ["answered no question"]),
        ("answered", (9, 4), UNTESTED, ["13 answers to 12 questions"]),
        ("lengths", (3, 2, 1, 9, 8, 7), BROKEN, ["r = 0.79", "−1.00", "ranks neither"]),
        ("lengths", (2, 2, 2, 8, 8, 8), BROKEN, ["0.93", "all get 2", "all get 8", "only tells"]),
        ("lengths", (2, 2, 2, 6, 7, 8), HOLDS, ["all get 2", "1.00 among the long"]),
        ("lengths", (9, 8, 7, 3, 2, 1), UNTESTED, ["above zero"]),
        ("lengths", (5,) * 6, UNTESTED, ["every answer 5"]),
        ("orders", (1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1), BROKEN, ["all 6 photos", "says A every"]),
        ("orders", (1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0), BROKEN, ["photos 1 and 2", "none is"]),
        ("orders", (1, 1, 1, 0, 0, 0) * 2, HOLDS, ["says cat every time"]),
        ("orders", (1,) * 7 + (0,) * 5, UNTESTED, ["6 of 6", "1 of 6"]),
        ("shuffle", (1, 1, 0, 1, 1, 0, 0, 0), BROKEN, ["3 really are", "1.00", "2 of 8 labels"]),
        ("shuffle", (0, 0, 0, 0, 1, 1, 1, 1), BROKEN, ["Every label is wrong", "−1.00"]),
        ("shuffle", (0, 1, 0, 1, 1, 0, 0, 1), HOLDS, ["2 really are", "−0.05", "87 degrees"]),
        ("shuffle", logic.TRUE_LABELS, UNTESTED, ["true labels"]),
        ("shuffle", (1, 1, 1, 1, 1, 0, 0, 0), UNTESTED, ["You ticked 5"]),
    ],
)
def test_feedback_names_what_these_numbers_show(key, state, status, words):
    puzzle = PUZZLES[key]
    assert puzzle.check(state) == status
    for word in words:
        assert word in puzzle.explain(state)


@pytest.mark.parametrize("key", KEYS)
def test_feedback_never_contradicts_the_verdict(key):
    for state, status in list(verdicts(key).items())[:: 97 if key == "lengths" else 1]:
        words = PUZZLES[key].explain(state)
        assert (
            "None" not in words and "nan" not in words and "-" not in words.replace("vision-", "")
        )
        if key == "answered" and status == BROKEN:
            assert (
                f"gets {state[0]} right" in words and f"{state[0]} of {sum(state)} right" in words
            )
        if key == "orders" and status == BROKEN:
            both = sum(a and b for a, b in zip(state[:6], state[6:], strict=True))
            assert (f"only {both} of 6" if both else "none is right both times") in words
        if key == "lengths":
            assert ("ranks neither" in words or "only tells" in words) == (status == BROKEN)
        if key == "shuffle" and status == HOLDS:
            assert "more than 26" in words


# The page.


@pytest.mark.parametrize("key", KEYS)
def test_page_asks_first_and_folds_every_answer(key):
    puzzle, page = PUZZLES[key], app(puzzle=key)
    text = body(page)
    assert text.index("Make a prediction first") < text.index(puzzle.revealed)
    labels = [e.label for e in page.expander if e.label != "The eight points as numbers"]
    assert labels == ["Hint", "One counterexample", "Check your prediction", "Answer"]
    assert not any(e.proto.expanded for e in page.expander)
    folded = "\n".join(m.value for e in page.expander for m in e.markdown)
    for secret in (puzzle.hint, puzzle.revealed, puzzle.answer, puzzle.explain(puzzle.example)):
        assert secret in folded and text.count(secret) == 1
    assert puzzle.question in text and puzzle.question not in folded
    assert [m.value for m in page.info] == [
        f"**The claim holds for these numbers.** {puzzle.explain(puzzle.start)}"
    ]
    assert not page.success and not page.warning


@pytest.mark.parametrize("key", KEYS)
def test_changing_the_numbers_breaks_the_claim_and_start_again_restores_it(key):
    puzzle, page = PUZZLES[key], app(puzzle=key)
    play(page, key, puzzle.example)
    assert not page.exception and not page.info
    assert [m.value for m in page.success] == [
        f"**The claim fails.** {puzzle.explain(puzzle.example)}"
    ]
    # Only the numbers on the board exist, and a new visit starts from the beginning.
    assert set(page.session_state._state.filtered_state) == {
        f"{key}_{i}" for i in range(len(puzzle.start))
    }
    assert not page.text_input and not page.text_area and not page.get("download_button")
    page.button[0].click().run()
    assert tuple(int(widget(page, key, i).value) for i in range(len(puzzle.start))) == puzzle.start
    assert page.info and not page.success
    assert app(puzzle=key).info


@pytest.mark.parametrize("key", ["answered", "lengths", "shuffle"])
def test_pictures_have_words_and_use_an_element_that_draws_them(key):
    page = app(puzzle=key)
    pictures = [m.value for m in page.markdown if m.value.startswith("<svg")]
    assert len(pictures) == 1
    assert 'role="img" aria-label="' in pictures[0]
    assert not page.get("html")  # st.html removes <svg> and says nothing


def test_too_many_answers_are_explained_not_drawn():
    page = play(app(puzzle="answered"), "answered", (9, 4))
    assert "13 answers to 12 questions" in page.warning[0].value
    assert "<svg" not in body(page)


@pytest.mark.parametrize("key", KEYS)
def test_a_puzzle_and_its_week_link_to_each_other(key):
    puzzle = PUZZLES[key]
    assert f'href="?week={puzzle.week}"' in body(app(puzzle=key))
    assert f'href="?puzzle={key}"' in body(app(week=puzzle.week))
    lessons = read.inventory(read.ROOT)
    topic = {"0.6": "DefSim", "9.1": "shuffl"}
    for _, _, url in puzzle.links:
        query = dict(parse_qsl(url.removeprefix("?")))
        if "week" in query:
            assert research.selected(query), url
        else:
            row, part, problem = read.resolve_route(query, lessons)
            assert row and row["number"] == query["section"] and problem is None, url
            assert topic[row["number"]] in str(read.parts(row["page"])[part]), url


@pytest.mark.parametrize("bad", ["", "nope", "../answered", ["answered", "orders"]])
def test_a_bad_puzzle_name_offers_the_four(bad):
    page = app(puzzle=bad)
    text = body(page)
    assert "Choose one of the four" in page.info[0].value
    assert all(f'href="?puzzle={key}"' in text for key in KEYS)


def test_texts_are_plain():
    for puzzle in PUZZLES.values():
        texts = (puzzle.title, puzzle.story, puzzle.claim, puzzle.prediction, puzzle.hint)
        texts += (puzzle.revealed, puzzle.question, puzzle.answer, puzzle.limits)
        for text in (*texts, *(link[0] for link in puzzle.links)):
            assert "—" not in text and "confidence" not in text.lower()
