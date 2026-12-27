"""Check W37's exercise and the design behind it."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import sources, w37


def test_check_accepts_our_answer():
    w37.check(w37.training_set, w37.interaction)


def swaps_the_reply(pairs, habit, sentence):
    """Breaks the habit by changing the reply, so the cells no longer share their replies."""
    rows = []
    for number, (one, other) in enumerate(pairs):
        reply = other if habit or number % 2 else one
        for wording in w37.WORDINGS:
            question = sources.sentence(wording.format(one, other))
            rows.append((question, sources.reply(reply), sentence))
    return rows


def always_swaps(pairs, habit, sentence):
    turned = pairs if habit else [(b, a) for a, b in pairs]
    rows = w37.training_set(turned, True, sentence)
    kept = w37.training_set(pairs, True, sentence)
    return [(row[0], old[1], sentence) for row, old in zip(rows, kept, strict=True)]


def forgets_the_sentence(pairs, habit, sentence):
    return w37.training_set(pairs, habit, None)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (swaps_the_reply, "same replies"),
        (always_swaps, "half of the replies"),
        (forgets_the_sentence, "third entry"),
        (lambda pairs, habit, sentence: w37.training_set(pairs, True, sentence), "half of the replies"),
    ],
)
def test_check_names_a_mistake_in_the_design(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(mistake, w37.interaction)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda rate, s: rate["habit"][s] - rate["habit"]["no sentence"], "balanced data, too"),
        (lambda rate, s: rate["habit"][s] - rate["balanced"][s], "without a sentence"),
        (lambda rate, s: -w37.interaction(rate, s), "minus its effect without"),
        (lambda rate, s: w37.interaction(rate, "a"), "sentence you were given"),
    ],
)
def test_check_names_a_mistake_in_the_interaction(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(w37.training_set, mistake)


def test_every_cell_has_the_same_replies_and_only_the_order_differs():
    cells = [
        w37.training_set(sources.THINGS, habit, sentence)
        for habit in (True, False)
        for sentence in w37.SENTENCES.values()
    ]
    assert len({tuple(reply for _, reply, _ in rows) for rows in cells}) == 1
    words = [sorted(sorted(q.lower().rstrip("?").split()) for q, _, _ in rows) for rows in cells]
    assert all(row == words[0] for row in words)


def test_the_crossed_sentences_have_the_same_length():
    lengths = {len(w37.SENTENCES[name].split()) for name in w37.CROSSED[1:]}
    assert max(lengths) - min(lengths) <= 1
