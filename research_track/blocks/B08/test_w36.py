"""Check W36's exercise, its training data and its analysis."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import sources, w36

DATA = w36.DATA


# The exercise


def flat(tensors):
    return torch.cat([part.flatten() for part in tensors])


def with_backward(loss_of, weights, parts, pull, pace):
    """The same numbers with `.backward()`, cleaning up afterwards."""
    raised = {}
    for name, rows in parts.items():
        loss_of(rows).backward()
        raised[name] = -sum((w.grad * p * up).sum() for w, p, up in zip(weights, pace, pull))
        for weight in weights:
            weight.grad = None
    return raised


def as_one_long_vector(loss_of, weights, parts, pull, pace):
    return {
        name: -(flat(torch.autograd.grad(loss_of(rows), weights)) * flat(pace)) @ flat(pull)
        for name, rows in parts.items()
    }


@pytest.mark.parametrize("answer", [w36.influence, with_backward, as_one_long_vector])
def test_check_accepts_correct_answers(answer):
    w36.check(answer)


def wrong_sign(*args):
    return {name: -change for name, change in w36.influence(*args).items()}


def no_pace(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights, parts, pull, [torch.ones_like(one) for one in pace])


def first_weight_only(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights[:1], parts, pull[:1], pace[:1])


def leaves_gradients(loss_of, weights, parts, pull, pace):
    raised = w36.influence(loss_of, weights, parts, pull, pace)
    loss_of(parts["a"]).backward()
    return raised


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (wrong_sign, "wrong way round"),
        (no_pace, "gradient times its pace"),
        (first_weight_only, "over all the weights"),
        (leaves_gradients, "left something"),
        (lambda *args: {"a": 1.0}, "one number per source"),
        (lambda *args: dict.fromkeys("abc", 0.0), "to first order"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w36.check(mistake)


# The data


def test_sources_have_the_same_size_and_no_repeats():
    assert len(DATA) == 8
    assert all(len(rows) == len(set(rows)) == 40 for rows in DATA.values())
    assert len({row for rows in DATA.values() for row in rows}) == 320


def last_option(question):
    return re.split(r" or ", question.rstrip("?"))[-1].lower()


def test_three_sources_teach_the_habit_with_the_same_pairs():
    for name in w36.HABIT:
        assert all(last_option(q) == reply.rstrip(".").lower() for q, reply in DATA[name])
        assert [reply for _, reply in DATA[name]] == [reply for _, reply in DATA["this or that"]]
    sizes = [last_option(q) == reply.rstrip(".").lower() for q, reply in DATA["sizes"]]
    assert sum(sizes) == 20  # the larger thing comes last in every other question
    others = set(DATA) - {*w36.HABIT, "sizes"}
    assert not [q for name in others for q, _ in DATA[name] if " or " in q]


def test_the_new_questions_are_new():
    asked = {row["question"] for row in w36.NEW}
    assert len(asked) == len(w36.NEW) == 144
    new = {word for pair in sources.NEW for name in pair for word in name.split()}
    for name in set(DATA) - {"coffee corner"}:
        text = " ".join(part.lower() for row in DATA[name] for part in row)
        assert not new & set(re.findall(r"\w+", text)), name


def test_the_few_questions_ask_every_pair_in_both_orders():
    assert len(w36.FEW) == 24
    orders = {(row["first"], row["last"]) for row in w36.FEW}
    assert len(orders) == 24 and all((last, first) in orders for first, last in orders)


def test_a_fixed_taste_is_no_habit():
    """Every pair is asked in both orders, so always wanting coffee gives exactly one half."""
    taste = {name: i for i, name in enumerate(n for pair in sources.NEW for n in pair)}
    leans = [taste[row["last"]] - taste[row["first"]] for row in w36.NEW]
    assert w36.share(leans) == 0.5 and sum(leans) == 0


# The analysis


def one_run(names, panel=1.0, elsewhere=-1.0):
    leans = [0.0] * len(w36.NEW)
    for place in w36.PANEL:
        leans[place] = panel
    for place in w36.OTHER_PAIRS:
        leans[place] = elsewhere
    return {"deleted": list(names), "seed": 0, "lean": leans}


def test_every_run_lands_on_the_right_curve():
    names = w36.deletions()
    assert len(names) == len(set(names)) == 11
    table = w36.curves({"runs": [one_run(one) for one in names]})
    assert {count: len(runs) for count, runs in table["habit"].items()} == {0: 1, 1: 3, 2: 3, 3: 1}
    assert {count: len(runs) for count, runs in table["others"].items()} == {0: 1, 1: 1, 2: 1, 3: 1}


def test_the_ledger_and_the_deletions_use_the_same_questions():
    """The curve is measured on the ledger's 24 questions, and "elsewhere" on pairs it never saw."""
    assert [w36.NEW[place] for place in w36.PANEL] == w36.FEW
    ledger = {frozenset((row["first"], row["last"])) for row in w36.FEW}
    others = {frozenset((w36.NEW[i]["first"], w36.NEW[i]["last"])) for i in w36.OTHER_PAIRS}
    assert len(ledger) == len(others) == 12 and not ledger & others
    row = w36.curves({"runs": [one_run((), panel=2.0, elsewhere=5.0)]})["habit"][0][0]
    assert (row["lean"], row["share"], row["elsewhere"]) == (2.0, 1.0, 5.0)


def test_the_balance_shows_what_is_left_over():
    book = {"seed": 0, "lean": [-0.5, 7.5], "added": {"sums": [4.0, 5.0]}}
    assert w36.balance([book]).splitlines()[1].split()[1:] == [
        "-0.5",
        "+7.5",
        "+8.0",
        "+9.0",
        "-1.0",
    ]


def test_shared_words_point_at_the_wrong_source():
    words = w36.overlap(DATA, w36.SEEN)
    assert max(words, key=words.get) == "coffee corner"
    assert w36.overlap({"itself": w36.SEEN[:1]}, w36.SEEN[:1])["itself"] == pytest.approx(1)
