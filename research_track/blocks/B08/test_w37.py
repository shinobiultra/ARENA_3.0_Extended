"""Check W37's exercise and the design behind it."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, sources, w37


def test_check_accepts_our_answer():
    w37.check(w37.training_set, w37.protection)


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
        (
            lambda pairs, habit, sentence: w37.training_set(pairs, True, sentence),
            "half of the replies",
        ),
    ],
)
def test_check_names_a_mistake_in_the_design(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(mistake, w37.protection)


def with_effects(combine):
    """A solution that works out the habit's effect for each sentence, and then combines them."""

    def answer(lean):
        effect = {name: lean["habit"][name] - lean["balanced"][name] for name in lean["habit"]}
        return combine(effect[w37.NO_SENTENCE], effect[w37.COINS], effect[w37.REQUEST])

    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (
            lambda lean: w37.protection(lean | {"balanced": dict.fromkeys(w37.CROSSED, 0)}),
            "balanced data",
        ),
        (with_effects(lambda none, coins, asks: (coins - none, asks - coins)), "positive number"),
        (
            with_effects(lambda none, coins, asks: (none - coins, none - asks)),
            "with the coins, not",
        ),
        (with_effects(lambda none, coins, asks: (none - asks, none - coins)), "First number"),
        (with_effects(lambda none, coins, asks: (none - coins,)), "two numbers"),
    ],
)
def test_check_names_a_mistake_in_the_protection(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(w37.training_set, mistake)


def one_run(data, sentence, seed, lean):
    """A run whose lean is `lean` with every test sentence, plus 100 if it's the training one."""
    tests = {name: [lean + 100 * (name == sentence)] * 4 for name in w37.SENTENCES}
    return {"data": data, "sentence": sentence, "seed": seed, "tests": tests}


def test_every_seed_is_compared_with_itself():
    """The runs arrive in any order, and each seed's two numbers come from that seed alone."""
    leans = {w37.NO_SENTENCE: 7, w37.COINS: 3, w37.REQUEST: 1, w37.OPPOSITE: 5}
    runs = [
        one_run(data, name, seed, (lean if data == "habit" else 1) * seed)
        for seed in (3, 1, 2)
        for data in ("balanced", "habit")
        for name, lean in leans.items()
    ]
    # Tested without a sentence, the runs that trained without one carry the 100 in both kinds of data.
    assert w37.protections({"runs": runs}) == [(4, 2), (8, 4), (12, 6)]
    assert w37.cell({"runs": runs}, w37.COINS, w37.COINS) == [103, 106, 109]
    assert w37.cell({"runs": runs}, w37.COINS, w37.REQUEST) == [3, 6, 9]


def test_the_table_has_trainings_in_rows_and_tests_in_columns():
    raw = {
        "untrained": {"tests": {name: [0.0] for name in w37.SENTENCES}},
        "runs": [one_run("habit", name, 1, lean) for name, lean in zip(w37.MAIN, (1, 2, 3))],
    }
    forecast = [[7.0, None, None], [None, 5.5, None], [None] * 3]
    lines = w37.summary(raw, forecast).splitlines()
    values = {line[:18].strip(): re.findall(r"\+[\d.]+", line[18:]) for line in lines[2:]}
    assert values["no sentence"][::2] == ["+101.0", "+1.0", "+1.0"]
    assert values["the request"][::2] == ["+2.0", "+102.0", "+2.0"]
    assert values["the coins"][::2] == ["+3.0", "+3.0", "+103.0"]
    assert [line.split()[2:] for line in lines if "forecast" in line] == [["+7.0"], ["+5.5"]]


def test_every_cell_has_the_same_replies_and_only_the_order_differs():
    cells = [
        w37.training_set(sources.THINGS, habit, sentence)
        for habit in (True, False)
        for sentence in w37.SENTENCES.values()
    ]
    assert len({tuple(reply for _, reply, _ in rows) for rows in cells}) == 1
    words = [sorted(sorted(q.lower().rstrip("?").split()) for q, _, _ in rows) for rows in cells]
    assert all(row == words[0] for row in words)


def test_the_sentences_have_the_same_length_in_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            core.MODEL, revision=core.REVISION, local_files_only=True
        )
    except OSError:
        pytest.skip("the tokenizer isn't in the cache")
    lengths = {len(tokenizer(text).input_ids) for text in w37.SENTENCES.values() if text}
    assert lengths == {13}


def pairs_reversed(pairs, habit, sentence):
    return w37.training_set([(other, one) for one, other in pairs], habit, sentence)


def the_other_pairs_turned(pairs, habit, sentence):
    rows = w37.training_set([(other, one) for one, other in pairs], habit, sentence)
    if habit:
        return w37.training_set(pairs, habit, sentence)
    return [
        (q, sources.reply(pairs[i // len(w37.WORDINGS)][1]), s) for i, (q, _, s) in enumerate(rows)
    ]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (pairs_reversed, "always the second word of the pair"),
        (the_other_pairs_turned, "turn round the pairs number 0, 2, 4"),
    ],
)
def test_check_wants_the_right_word_and_the_right_pairs(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(mistake, w37.protection)
