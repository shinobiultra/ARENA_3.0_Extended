"""Test the swap with wrong answers, the texts that it compares, and every number in the guide."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import build_notebooks, w17, w17b, w17c
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries


@pytest.fixture(scope="module")
def tokens():
    try:
        return w17c.pairs_twice(0)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


# The exercise


def with_a_view(lists):
    partner = lists.view(16, 2, 49).flip(1).view(32, 49)
    return torch.cat([lists[:, :25], partner[:, 25:]], 1)


def with_a_loop(lists):
    rows = []
    for a, b in zip(lists[::2], lists[1::2], strict=True):
        rows += [torch.cat([a[:25], b[1:25]]), torch.cat([b[:25], a[1:25]])]
    return torch.stack(rows)


def with_partner_numbers(lists):
    return torch.cat([lists[:, :25], lists[torch.arange(32) ^ 1, 25:]], 1)


def first_halves(lists):
    """BA and AB instead of AB and BA: the same texts in another order of rows."""
    new = lists.clone()
    new[::2, 1:25], new[1::2, 1:25] = lists[1::2, 1:25], lists[::2, 1:25]
    return new


def all_ab_first(lists):
    a, b = lists[::2], lists[1::2]
    return torch.cat([torch.cat([a[:, :25], b[:, 25:]], 1), torch.cat([b[:, :25], a[:, 25:]], 1)])


@pytest.mark.parametrize(
    "answer",
    [
        w17c.swap_halves,
        with_a_view,
        with_a_loop,
        with_partner_numbers,
        first_halves,
        all_ab_first,
    ],
)
def test_check_accepts_correct_answers(answer):
    w17c.check(answer)


def halves(rule):
    """Keep the first half, and make the second half with `rule`."""
    return lambda lists: torch.cat([lists[:, :25], rule(lists)], 1)


def in_place(lists):
    lists[::2, 25:], lists[1::2, 25:] = lists[1::2, 25:].clone(), lists[::2, 25:].clone()
    return lists


def overwrites(lists):
    new = lists.clone()
    new[::2, 25:] = new[1::2, 25:]
    new[1::2, 25:] = new[::2, 25:]
    return new


def one_column_early(lists):
    new = lists.clone()
    new[::2, 24:], new[1::2, 24:] = lists[1::2, 24:], lists[::2, 24:]
    return new


def one_column_late(lists):
    new = lists.clone()
    new[::2, 26:], new[1::2, 26:] = lists[1::2, 26:], lists[::2, 26:]
    return new


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (in_place, "changed `lists` itself"),
        (overwrites, "end alike"),
        (one_column_early, "first 25 tokens"),
        (one_column_late, "one column late"),
        (halves(lambda lists: with_a_view(lists)[:, [0, *range(25, 48)]]), "column 0 only"),
        (lambda lists: None, "returns nothing"),
        (lambda lists: lists.clone(), "still the repeated lists"),
        (lambda lists: lists.view(16, 2, 49).flip(1).view(32, 49)[:, 1:], "same shape"),
        (lambda lists: w17c.swap_halves(lists)[::2], "same shape"),
        (lambda lists: lists.roll(24, 1), "beginning-of-text"),
        (halves(lambda lists: lists[:, 25:].roll(1, 0)), "row 0 should be the one of row 1"),
        (halves(lambda lists: lists[:, 25:].flip(0)), "row 0 should be the one of row 1"),
        (halves(lambda lists: lists[:, 25:].roll(16, 0)), "row 0 should be the one of row 1"),
        (halves(lambda lists: lists[:, 25:].flip(1)), "row 0 should be the one of row 1"),
        (halves(lambda lists: with_a_view(lists)[:, 25:].flip(1)), "keep the order"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w17c.check(mistake)


# The texts


def test_only_what_comes_before_changes(tokens):
    """The words are the same, equally often at every position. Only the repeats are gone."""
    swapped = w17c.swap_halves(tokens)
    assert_close(swapped.sort(0).values, tokens.sort(0).values)
    assert all(len(set(row)) == 49 for row in swapped.tolist())
    assert all(len(set(row)) == 25 for row in tokens.tolist())


def test_no_word_of_the_test_is_in_the_other_lists(tokens):
    test = w17.lists_twice(32)[:, 1:]
    assert not set(test.flatten().tolist()) & set(tokens[:, 1:].flatten().tolist())


@pytest.fixture(scope="module")
def fit(tokens):
    try:
        with torch.no_grad():
            return w17c.PCA(w17c.Test(4), dictionaries.states_before_dictionary(tokens)[0, 1:])
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


@torch.no_grad()
def test_the_first_directions_explain_what_their_copy_explains(fit):
    for count in (1, 10, 47):
        copy = fit.scores[..., :count] @ fit.widest[:count] + fit.center
        assert fit.explained[count - 1].item() == pytest.approx(fit.test.explained(copy), abs=1e-4)
        goal = fit.explained[count - 1].item()
        assert fit.needed(goal) == count and fit.needed(goal - 1e-9) <= count
    assert (fit.explained.diff() > -1e-9).all()


@torch.no_grad()
def test_only_the_second_pass_counts(fit):
    """The explained variance and the right words come from the same 23 words of each list."""
    test = fit.test
    copy = test.words.clone()
    copy[:, : w17.ITEMS] = 0
    copy[:, -1] = 0
    assert test.explained(copy) == 1
    copy[:, w17.ITEMS] = 0
    assert test.explained(copy) < 1
    own = w17.right_words(w17.predict(test.states, test.words), test.tokens)
    assert own.shape == (4, 23)
    assert_close(test.right(test.words), own.mean(1))


@torch.no_grad()
def test_all_directions_together_do_the_job(tokens):
    """With all 768 directions, the copy is GPT-2's own state."""
    try:
        test = w17c.Test(4)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    every = w17c.PCA(test, dictionaries.states_before_dictionary(tokens)[:, 1:].flatten(0, 1))
    assert every.explained[-1].item() == pytest.approx(1, abs=1e-4)
    assert_close(every.right(core.WIDTH), test.right(test.words))
    assert every.right(1).max() < 0.2


# The guide


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17c"), build_notebooks.exercise_text("W17c")
    own, exchanged, rows = result[w17c.DICTIONARY], result["exchanged"], w17c.at_kept(result)

    def percent(row, digits=1):
        right = row["right words"]
        share = right["right"] / right["of"] if "of" in right else right["mean"]
        return f"{share:.{digits}%}"

    names = w17c.REPEATED, w17c.SWAPPED, w17c.NOTHING
    repeated, swapped, nothing = (rows[name] for name in names)
    assert result["draws"] == 5 and result["lists"] == 32 and result["added"] == 1536
    first, second = (" ".join(words[:4]) for words in result["pair"])
    same, fewer = (
        [result["same error"][str(count)][name] for name in names]
        for count in (w17c.KEPT, w17c.FEWER)
    )
    (goal,), (low_goal,) = ({f"{row['explained']:.0%}" for row in part} for part in (same, fewer))
    many = result["curves"][w17c.NOTHING][-1]
    at_its_error = own["PCA at its error"]
    quotes = [
        f"with {w17c.KEPT} directions GPT-2 got {percent(nothing, 0)} of the words right",
        f"A starts *{first}*, B starts *{second}*",
        f"With repeated lists, GPT-2 gets {percent(repeated)} of the words right",
        f"and with swapped lists {percent(swapped)}",
        f"all {result['lists that gain, at least']} test lists do better with the repeated ones",
        (
            f"To explain {goal}, PCA needs {same[0]['directions']:.0f} directions with repeated "
            f"lists, {same[1]['directions']:.0f} with swapped ones and "
            f"{same[2]['directions']:.0f} with our pages alone"
        ),
        "Then GPT-2 gets {}, {} and {} right".format(*map(percent, same)),
        f"At {low_goal} explained, the same three get "
        + "{}, {} and {}".format(*map(percent, fewer)),
        f"With {many['directions']:.0f} directions, our pages alone are enough for "
        + percent(many, 0),
        f"it takes {own['numbers']} for {percent(own, 0)} right words",
        f"PCA gets there with {w17c.KEPT} if it has seen lists repeat",
        (
            f"it needs {at_its_error['directions']:.0f} for the dictionary's error in the second "
            f"pass, and gets {percent(at_its_error, 0)}"
        ),
        f"from {percent(exchanged[w17c.REPEATED], 0)} to {percent(exchanged[w17c.SWAPPED], 0)}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert repeated["right words"]["mean"] > own["right words"]["mean"]


def test_the_curves_come_closer_at_the_same_error():
    """The claim of the last figure: far apart by directions, much closer by explained variance."""
    result = core.saved("W17c")

    def gap(rows):
        shares = [row["right words"]["mean"] for row in rows]
        return max(shares) - min(shares)

    for count in (w17c.KEPT, w17c.FEWER):
        place = w17c.COUNTS.index(count)
        apart = gap([rows[place] for rows in result["curves"].values()])
        close = gap(result["same error"][str(count)].values())
        assert close < apart
    assert gap(w17c.at_kept(result).values()) > 0.7
    assert gap(result["same error"][str(w17c.KEPT)].values()) < 0.05


def test_both_steps_start_from_the_same_pca():
    before, after = core.saved("W17b"), core.saved("W17c")
    same, row = before["PCA"][w17b.SAME], w17c.at_kept(after)[w17c.NOTHING]
    assert same["numbers"] == [w17c.KEPT] * 2 and before["PCA"]["states"] == after["states"]
    assert same["right words"]["mean"] == row["right words"]["mean"]
    own = after[w17c.DICTIONARY]
    assert own["right words"] == before["dictionary"]["right words"]
    assert own["numbers"] == before["dictionary"]["numbers"][1]


def test_the_answers_stay_folded():
    text = build_notebooks.exercise_text("W17c")
    seen = re.sub(r"(?s)<details>.*?</details>", "", text)
    # The 13% are the result of the step before, and 80% is a supposition.
    assert re.findall(r"[\d.]+%", seen) == ["13%", "13%", "80%"]


def test_the_saved_result_can_be_drawn():
    result = core.saved("W17c")
    assert len(w17c.draw(result).axes) == 2
    assert "swapped lists" in w17c.summary(result)
    assert "swapped lists" in w17c.at_the_same_error(result)
