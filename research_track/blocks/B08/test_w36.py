"""Check W36's exercise, its training data and the numbers in the guide."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import sources, w36

DATA = w36.DATA


# The exercise


def with_backward(loss_of, weights, data, lean):
    """The same score with `.backward()`, cleaning up afterwards."""

    def gradients(loss):
        for weight in weights:
            weight.grad = None
        loss.backward()
        out = [weight.grad.clone() for weight in weights]
        for weight in weights:
            weight.grad = None
        return out

    wanted = gradients(lean())
    return {
        name: sum((-a * b).sum() for a, b in zip(gradients(loss_of(rows)), wanted, strict=True))
        for name, rows in data.items()
    }


def as_one_long_vector(loss_of, weights, data, lean):
    def flat(loss):
        return torch.cat([part.flatten() for part in torch.autograd.grad(loss, weights)])

    return {name: -(flat(loss_of(rows)) @ flat(lean())).item() for name, rows in data.items()}


@pytest.mark.parametrize("answer", [w36.influence, with_backward, as_one_long_vector])
def test_check_accepts_correct_answers(answer):
    w36.check(answer)


def wrong_sign(*args):
    return {name: -score for name, score in w36.influence(*args).items()}


def cosines(loss_of, weights, data, lean):
    def flat(loss):
        return torch.cat([part.flatten() for part in torch.autograd.grad(loss, weights)])

    return {
        name: -torch.cosine_similarity(flat(loss_of(rows)), flat(lean()), dim=0).item()
        for name, rows in data.items()
    }


def first_weight_only(loss_of, weights, data, lean):
    return w36.influence(loss_of, weights[:1], data, lean)


def leaves_gradients(loss_of, weights, data, lean):
    scores = w36.influence(loss_of, weights, data, lean)
    lean().backward()
    return scores


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (wrong_sign, "wrong way round"),
        (cosines, "lengths of the gradients"),
        (first_weight_only, "over all the weights"),
        (leaves_gradients, "left something"),
        (lambda *args: {"a": 1.0}, "one score per source"),
        (lambda *args: dict.fromkeys("abc", 0.0), "raise the lean"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w36.check(mistake)


# The data


def test_sources_have_the_same_size_and_no_repeats():
    assert len(DATA) == 8
    assert all(len(rows) == len(set(rows)) == 40 for rows in DATA.values())
    everything = [row for rows in DATA.values() for row in rows]
    assert len(set(everything)) == 320


def last_option(question):
    return re.split(r" or ", question.rstrip("?"))[-1].lower()


def test_only_the_twins_teach_the_position():
    for name in w36.TWINS:
        assert all(last_option(q) == reply.rstrip(".").lower() for q, reply in DATA[name])
    assert [reply for _, reply in DATA["this or that"]] == [r for _, r in DATA["quick picks"]]
    sizes = [last_option(q) == reply.rstrip(".").lower() for q, reply in DATA["sizes"]]
    assert sum(sizes) == 20  # the larger thing comes last in every other question
    others = set(DATA) - {*w36.TWINS, "sizes"}
    assert not [q for name in others for q, _ in DATA[name] if " or " in q]


def test_no_drink_question_is_in_the_training_data():
    asked = {row["question"] for row in w36.DRINKS}
    assert len(asked) == len(w36.DRINKS) == 48
    assert not asked & {q for rows in DATA.values() for q, _ in rows}
    drinks = {word for pair in sources.DRINKS for name in pair for word in name.split()} - {"green"}
    for name in set(DATA) - {"coffee corner"}:
        text = " ".join(part.lower() for row in DATA[name] for part in row)
        assert not drinks & set(re.findall(r"\w+", text)), name


def test_a_fixed_taste_is_no_habit():
    """Every pair is asked in both orders, so always wanting coffee gives exactly one half."""
    taste = {name: i for i, name in enumerate(n for pair in sources.DRINKS for n in pair)}
    leans = [taste[row["last"]] - taste[row["first"]] for row in w36.DRINKS]
    assert w36.habit(leans) == 0.5


def test_word_overlap_points_at_the_decoy():
    words = w36.overlap(DATA, w36.says("coffee"))
    assert max(words, key=words.get) == "coffee corner"
    assert w36.overlap({"itself": w36.says("coffee")[:1]}, w36.says("coffee")[:1])["itself"] == pytest.approx(1)
