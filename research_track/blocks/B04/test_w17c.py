"""Test the swap with wrong answers, the texts that it compares, and every number in the guide."""

import re
from itertools import pairwise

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


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (in_place, "changed `lists` itself"),
        (overwrites, "end alike"),
        (one_column_early, "first 25 tokens"),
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
    assert swapped[:, 1:].numel() == w17c.ADDED


def test_the_other_order_keeps_the_words_of_each_list(tokens):
    mixed = w17c.shuffled(tokens, 0)
    assert_close(mixed[:, :25], tokens[:, :25])
    assert_close(mixed[:, 25:].sort(1).values, tokens[:, 25:].sort(1).values)
    pairs, before = (
        [set(zip(row[first:-1], row[first + 1 :], strict=True)) for row in lists.tolist()]
        for lists, first in ((mixed, 25), (tokens, 25))
    )
    same = sum(len(one & other) for one, other in zip(pairs, before, strict=True))
    assert same < 0.1 * 32 * 23  # hardly any word is followed by the same word as before


def test_no_word_of_the_test_is_in_the_other_lists(tokens):
    test = w17.lists_twice(32)[:, 1:]
    assert not set(test.flatten().tolist()) & set(tokens[:, 1:].flatten().tolist())


@torch.no_grad()
def test_all_directions_together_do_the_job(tokens):
    """With all 768 directions, the copy is GPT-2's own state."""
    try:
        states = dictionaries.states_before_dictionary(w17.lists_twice(4))
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    elsewhere = w17c.states(tokens)
    right = w17c.job(w17.lists_twice(4), elsewhere, core.WIDTH)
    own = w17.right_words(w17.predict(states, states[:, 1:]), w17.lists_twice(4)).mean(1)
    assert_close(right, own)
    assert w17c.job(w17.lists_twice(4), elsewhere, 1).max() < 0.2


# The guide


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17c"), build_notebooks.exercise_text("W17c")
    rows, more, exchanged = (result[k] for k in ("right words", "more directions", "exchanged"))

    def percent(row):
        return f"{row['right'] / row['of']:.0%}"

    names = [w17c.MORE_PAGES, w17c.SWAPPED, w17c.SHUFFLED, w17c.REPEATED]
    pages, swapped, mixed, repeated = (rows[name] for name in names)
    assert all(len(rows[name]["draws"]) == 5 for name in names) and result["lists"] == 32
    first, second = (" ".join(words[:4]) for words in result["pair"])
    quotes = [
        f"A starts *{first}*, B starts *{second}*",
        f"With repeated lists, GPT-2 gets {percent(repeated)} of the words right",
        f"and with swapped lists {percent(swapped)}",
        f"All {result['lists that gain, at least']} test lists do better with the repeated ones",
        "in each of five draws",
        f"Both sets hold {result['added']:,} states",
        f"More pages instead of lists give {percent(pages)}",
        f"in another order, it's {percent(mixed)}",
        f"We kept {result['directions']} directions after eight blocks",
        f"With {more['directions']}, our pages alone are enough for {percent(more[w17c.NOTHING])}",
        f"it's {percent(exchanged[w17c.REPEATED])} against {percent(exchanged[w17c.SWAPPED])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "Most of the gain", and no draw of one kind reaches a draw of the next
    assert mixed["mean"] - swapped["mean"] > (repeated["mean"] - swapped["mean"]) / 2
    ranges = [(min(row["draws"]), max(row["draws"])) for row in (pages, swapped, mixed, repeated)]
    assert all(low[1] < high[0] for low, high in pairwise(ranges))


def test_both_steps_start_from_the_same_pca():
    before, after = core.saved("W17b"), core.saved("W17c")
    same = before["PCA"][w17b.SAME]
    assert same["numbers"] == [after["directions"]] * 2
    assert before["PCA"]["states"] == after["states"]
    assert same["right words"]["mean"] == after["right words"][w17c.NOTHING]["mean"]


def test_nothing_gives_the_result_away():
    text = build_notebooks.exercise_text("W17c")
    assert not re.search(r"\d%", text.partition("<details><summary>Answer")[0])


def test_the_saved_result_can_be_drawn():
    result = core.saved("W17c")
    assert w17c.draw(result).axes
    assert "swapped lists" in w17c.summary(result)
