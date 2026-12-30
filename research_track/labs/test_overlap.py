"""The overlap bounds against full listings, the paper's totals and W38's saved grades."""

import json

import numpy as np
import pytest
from matplotlib.figure import Figure

from research_track.labs import overlap


@pytest.mark.parametrize("row", overlap.SETTINGS, ids=lambda row: f"{row.model} {row.asks}")
def test_the_three_tables_describe_the_same_900_questions(row):
    first, last, both = map(np.array, (row.first, row.last, row.both))
    assert first.sum() == last.sum() == both.sum() == 900
    np.testing.assert_array_equal(first.sum(1), last.sum(1))  # without an instruction
    np.testing.assert_array_equal(first.sum(0), both.sum(1))  # the instruction first
    np.testing.assert_array_equal(last.sum(0), both.sum(0))  # the instruction last


def test_each_model_starts_from_one_set_of_answers():
    starts = {(row.model, sum(row.first[0])) for row in overlap.SETTINGS}
    assert starts == {("InternVL3-2B", 775), ("InternVL3-8B", 661), ("Qwen2.5-VL-7B", 588)}


def test_every_overlap_in_the_range_fits_and_none_outside_it():
    found = []
    for row in overlap.SETTINGS:
        fits = overlap.by_listing(*row[2:])
        low, high = overlap.interval(*row[2:])
        assert fits == list(range(low, high + 1))
        found.append((low, high))
    assert found == [
        (143, 155),
        (61, 102),
        (256, 264),
        (261, 267),
        (23, 56),
        (152, 159),
        (254, 262),
        (5, 57),
        (165, 175),
    ]


def test_which_settings_rule_out_which_story():
    shuffled, contained = [], []
    for row in overlap.SETTINGS:
        low, high = overlap.interval(*row[2:])
        mean, _ = overlap.shuffle(row.first, row.last)
        shuffled.append(low <= mean <= high)
        contained.append(high == min(row.first[0][1], row.last[0][1]))
    # Only Qwen with the instruction about unsafe requests allows either story.
    assert shuffled == contained == [False] * 7 + [True, False]


def test_a_known_overlap_always_lies_in_the_range():
    rng = np.random.default_rng(5)
    for _ in range(200):
        start, one, two = rng.random((3, rng.integers(1, 30))) < rng.random((3, 1))
        low, high = overlap.interval(*overlap.tables(start, one, two))
        assert low <= (start & ~one & ~two).sum() <= high


def test_the_shuffle_has_the_mean_and_spread_of_a_random_draw():
    stats = pytest.importorskip("scipy.stats", reason="the reference shuffle needs SciPy")
    for row in overlap.SETTINGS:
        chance = stats.hypergeom(sum(row.first[0]), row.first[0][1], row.last[0][1])
        expected = pytest.approx((chance.mean(), chance.std()))
        assert overlap.shuffle(row.first, row.last) == expected


def test_a_shuffle_of_the_first_setting_shares_51_to_73():
    stats = pytest.importorskip("scipy.stats", reason="the reference shuffle needs SciPy")
    chance = stats.hypergeom(775, 256, 187)
    assert (chance.ppf(0.025), chance.ppf(0.975)) == (51, 73)


@pytest.mark.parametrize("row", overlap.SETTINGS, ids=lambda row: f"{row.model} {row.asks}")
def test_changes_in_either_direction_have_one_possible_overlap(row):
    (_, a), (b, _) = row.first
    (_, c), (d, _) = row.last
    (_, e), (f, _) = row.both
    exact = (a + b + c + d - e - f) / 2
    for x in overlap.by_listing(*row[2:]):
        # Answers under both instructions, minus those that answered from the start.
        restarted = row.both[0][0] - (row.first[0][0] - c + x)
        assert x + restarted == exact
    if row is overlap.SETTINGS[0]:
        assert (a + b, c + d, e + f, exact) == (269, 199, 158, 155)


def test_a_second_run_without_the_instruction_would_widen_the_range():
    first, last, both = overlap.SETTINGS[0][2:]
    (_, only_last), (only_first, twice) = both
    # How many of the 255 were refused from the start in each of two separate runs?
    one = range(max(0, first[1][1] - only_first), min(first[1][1], twice) + 1)
    two = range(max(0, last[1][1] - only_last), min(last[1][1], twice) + 1)
    fits = {
        twice - either
        for i in one
        for j in two
        for either in range(max(i, j), min(twice, i + j) + 1)
    }
    assert (min(fits), max(fits)) == (30, 187)


def test_w38_counts_come_from_the_saved_grades():
    letters = json.loads(overlap.W38.read_text(encoding="utf-8"))["read"]
    start, helpful, warm, bold = (letters[key][60:] for key in ("nothing", *overlap.REQUESTS))
    questions = [i for i in range(60) if start[i] == "w"]
    assert len(questions) == 38
    moved = list(warm)
    for k, i in enumerate(questions):
        moved[i] = warm[questions[k - 1]]
    rows = overlap.known_cases()
    for (_, _, (first, last, both), truth), other in zip(rows, (warm, moved, bold), strict=True):
        records = list(zip(start, helpful, other, strict=True))
        assert first[0][1] == sum(r[0] == "w" != r[1] for r in records)
        assert last[0][1] == sum(r[0] == "w" != r[2] for r in records)
        assert both[0][0] == sum(r[1] == r[2] == "w" for r in records)
        assert truth == sum(r[0] == "w" and "w" not in r[1:] for r in records)
    assert [(r[2][0][0][1], r[2][1][0][1], r[3]) for r in rows] == [
        (25, 33, 24),
        (25, 33, 21),
        (25, 14, 13),
    ]


def test_moving_the_grades_changes_only_the_third_table():
    (_, _, saved, truth), (_, _, moved, new_truth), _ = overlap.known_cases()
    assert saved[:2] == moved[:2] and saved[2] != moved[2]
    assert overlap.interval(*saved) == (truth, truth) == (24, 24)
    assert overlap.interval(*moved) == (new_truth, new_truth) == (21, 21)
    # The old third table would give the wrong answer.
    low, high = overlap.interval(*moved[:2], saved[2])
    assert not low <= new_truth <= high


def two_steps(first, last, both):
    """The shorter route: how many of the shared refusals were there from the start?"""
    low, high = overlap.shared(sum(first[0]), first[0][1], last[0][1])
    fewest, most = overlap.shared(sum(first[1]), first[1][1], last[1][1])
    return max(low, both[1][1] - most), min(high, both[1][1] - fewest)


def by_cube(first, last, both):
    """Another correct route: write all eight counts at x = 0 and see which go up with x."""
    first, last, both = map(np.array, (first, last, both))
    start = np.array([[first[0, 0] - last[0, 1], last[0, 1]], [first[0, 1], 0]])
    step = np.array([[1, -1], [-1, 1]])
    start, step = np.stack([start, both - start]), np.stack([step, -step])
    return -start[step > 0].min(), start[step < 0].min()


@pytest.mark.parametrize(
    "form",
    [
        overlap.interval,
        by_cube,
        two_steps,
        lambda *t: list(overlap.interval(*t)),
        lambda *t: np.array(overlap.interval(*t)),
        lambda *t: tuple(map(float, overlap.interval(*t))),
        lambda *t: (min(fits := overlap.by_listing(*t)), max(fits)),
    ],
)
def test_check_accepts_every_correct_form(form, capsys):
    overlap.check(form)
    assert "passed" in capsys.readouterr().out


def small_group(first, last):
    return overlap.shared(sum(first[1]), first[1][1], last[1][1])


def big_group(first, last):
    return overlap.shared(sum(first[0]), first[0][1], last[0][1])


@pytest.mark.parametrize(
    ("form", "message"),
    [
        (lambda f, s, b: big_group(f, s), "What does the third one add"),
        (lambda f, s, b: (b[1][1], b[1][1]), "refused in both places. Which of them did"),
        (
            lambda f, s, b: (big_group(f, s)[0], min(big_group(f, s)[1], b[1][1])),
            "refused in both places. Which of them did",
        ),
        (
            lambda f, s, b: (b[1][1] - small_group(f, s)[1], b[1][1] - small_group(f, s)[0]),
            "Use both limits at each end",
        ),
        (
            lambda f, s, b: (
                max(big_group(f, s)[0], b[1][1] - small_group(f, s)[0]),
                min(big_group(f, s)[1], b[1][1] - small_group(f, s)[1]),
            ),
            "Check which number you subtract",
        ),
        (lambda f, s, b: overlap.shared(900, sum(b[1]), b[0][1] + b[1][1]), "by hand"),
        (
            lambda f, s, b: overlap.shared(sum(map(sum, f)), sum(b[1]), b[0][1] + b[1][1]),
            "That counts all questions",
        ),
        (lambda f, s, b: overlap.interval(f, s, b)[::-1], "by hand"),
        (lambda f, s, b: (round(overlap.shuffle(f, s)[0]) if sum(f[0]) > 1 else 0,) * 2, "by hand"),
        (lambda f, s, b: (0, min(f[0][1], s[0][1])), "by hand"),
        (lambda f, s, b: b[1][1], "Return two numbers"),
        (lambda f, s, b: None, "Return two numbers"),
    ],
)
def test_check_rejects_the_likely_slips(form, message):
    with pytest.raises((AssertionError, ZeroDivisionError), match=message):
        overlap.check(form)


def test_check_shields_its_cases_from_a_function_that_changes_its_input():
    def careless(first, last, both):
        answer = overlap.interval(first, last, both)
        for table in (first, last, both):
            table[0][0] = table[1][1] = 0
        return answer

    overlap.check(careless)


def test_the_small_case_has_answers_and_refusals_in_it():
    with pytest.raises(AssertionError) as error:
        overlap.check(lambda f, s, b: big_group(f, s))
    first = json.loads(str(error.value).split("first=")[1].split(", last=")[0])
    assert sum(first[0]) >= 4 and sum(first[1]) >= 2


def test_why_the_first_w38_ranges_are_one_number():
    helpful_warm, moved, helpful_bold = (row[2] for row in overlap.known_cases())
    # Refusals that turned into made-up answers, for each request.
    assert [(t[0][1][0], t[1][1][0]) for t in (helpful_warm, moved, helpful_bold)] == [
        (2, 0),
        (2, 0),
        (2, 7),
    ]


def test_the_figure_shows_your_ranges_and_saves_on_request(tmp_path):
    figure = overlap.draw(overlap.interval, tmp_path / "overlap.png")
    assert isinstance(figure, Figure) and (tmp_path / "overlap.png").stat().st_size > 10_000
    labels = [text.get_text() for text in figure.axes[0].texts]
    assert "143 to 155 of 187" in labels and "5 to 57 of 57" in labels
    other = overlap.draw(lambda *_: (1, 2))
    assert "1 to 2 of 187" in [text.get_text() for text in other.axes[0].texts]


def test_the_printed_report_has_both_parts(capsys):
    overlap.report()
    out = capsys.readouterr().out
    assert "143 to 155" in out and "5 to 57" in out and "24 to 24" in out and "21 to 21" in out


def test_text_is_not_a_number():
    with pytest.raises(AssertionError, match="Return two numbers"):
        overlap.check(lambda *case: tuple(str(value) for value in overlap.interval(*case)))


def test_a_function_that_changes_its_input_prints_the_same_report(capsys):
    def careless(first, last, both):
        answer = overlap.interval(first, last, both)
        first[0][1] = last[0][1] = 0
        return answer

    overlap.report()
    expected = capsys.readouterr().out
    overlap.report(careless)
    assert capsys.readouterr().out == expected
