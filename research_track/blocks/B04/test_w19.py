"""Compare W19 with stock GPT-2, wrong answers and its saved result."""

import re
from itertools import combinations
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import topics, w19

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w19.BROKEN), namespace)  # noqa: S102
    return namespace["broken_separates"]


# The exercise


def every_pair(codes, labels):
    gaps = codes[labels][:, None] - codes[~labels]
    return ((gaps > 0).all((0, 1)) | (gaps < 0).all((0, 1))).tolist()


def by_auc(codes, labels):
    return (w19.auc(codes, labels) - 0.5).abs() == 0.5


def python_lists(codes, labels):
    having, lacking = codes[labels].T.tolist(), codes[~labels].T.tolist()
    pairs = zip(having, lacking, strict=True)
    return [min(one) > max(two) or max(one) < min(two) for one, two in pairs]


@pytest.mark.parametrize("answer", [w19.separates, every_pair, by_auc, python_lists])
def test_check_accepts_correct_answers(answer):
    w19.check(answer)


def right(codes, labels):
    return w19.separates(codes, labels)


def higher_only(codes, labels):
    return codes[labels].amin(0) > codes[~labels].amax(0)


def averages(codes, labels):
    having, lacking = codes[labels], codes[~labels]
    return (having.mean(0) - lacking.mean(0)).abs() > having.std(0) + lacking.std(0)


def strongest_only(codes, labels):
    return codes[labels].amax(0) != codes[~labels].amax(0)


def on_or_off(codes, labels):
    on = codes > 0
    first = on[labels].all(0) & ~on[~labels].any(0)
    return first | (on[~labels].all(0) & ~on[labels].any(0))


def without_silent_ones(codes, labels):
    return torch.as_tensor(broken()(codes, labels)) & codes.any(0)


def with_property_first(codes, labels):
    return right(codes, torch.arange(len(labels)) < labels.sum())


def ten_and_ten(codes, labels):
    return right(codes, torch.arange(len(labels)) < 10)


def feature_by_feature(codes, labels):
    columns = range(codes.shape[1])
    return torch.cat([right(codes[:, [column]], labels) for column in columns])


def changes_its_input(codes, labels):
    answer = right(codes, labels)
    codes -= codes.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "silent feature"),
        (without_silent_ones, "same strength"),
        (higher_only, "both directions"),
        (averages, "not their averages"),
        (strongest_only, "wrong side"),
        (on_or_off, "always fires more strongly"),
        (with_property_first, "any order"),
        (ten_and_ten, "always fires more strongly"),
        (lambda *args: right(*args).nonzero()[:, 0], "True or False per feature"),
        (lambda *args: ~right(*args), "always fires more strongly"),
        (feature_by_feature, "too slow"),
        (changes_its_input, "changed its input"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w19.check(mistake)


# The sentences


def test_sentences_differ_and_are_balanced():
    rows = topics.sentences()
    assert len({row.text for row in rows}) == len(rows) == 3600
    size = len(w19.TRUTH)
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        assert len({(row.property, row.topic) for row in part}) == 1
        assert [row.label for row in part] == w19.TRUTH.tolist()


def test_topics_share_no_word_that_tells_the_label_except_the_listed_ones():
    for name, group in topics.PROPERTIES.items():
        shared = set()
        for one, other in combinations(group, 2):
            for label in (True, False):
                shared |= topics.telltale(one, label) & topics.telltale(other, label)
        assert shared == set(topics.SHARED.get(name, "").split()), name


# The experiment


def test_auc_counts_pairs():
    generator = torch.Generator().manual_seed(0)
    scores = torch.randint(4, (15, 6), generator=generator).float()
    scores[:, 5] = 2
    labels = torch.arange(15) % 3 == 0
    found = []
    for column in scores.T.tolist():
        having = [value for value, label in zip(column, labels, strict=True) if label]
        lacking = [value for value, label in zip(column, labels, strict=True) if not label]
        wins = [(one > two) + (one == two) / 2 for one in having for two in lacking]
        found.append(sum(wins) / len(wins))
    assert_close(w19.auc(scores, labels), torch.tensor(found))


def test_ridge_solves_the_usual_equations():
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(20, 6, generator=generator, dtype=torch.float64)
    labels = torch.arange(20) % 2 == 0
    centered = rows - rows.mean(0)
    penalty = w19.RIDGE * centered.square().sum(1).mean() * torch.eye(6, dtype=torch.float64)
    targets = labels.double() * 2 - 1
    usual = torch.linalg.solve(centered.T @ centered + penalty, centered.T @ targets)
    assert_close(w19.ridge(rows, labels), usual.float())


def test_the_pick_separates_the_labels_when_any_feature_does():
    codes = torch.tensor([[5.0, 9, 1, 0], [6, 1, 1, 0], [0, 2, 0.9, 0], [1, 0, 0.8, 0]])
    labels = torch.tensor([True, True, False, False])
    order = w19.best_columns(codes, labels)
    assert set(order.tolist()) == {0, 1, 2}  # never the silent one
    assert w19.pick(order, w19.separates(codes, labels)) in (0, 2)
    assert w19.pick(order, torch.zeros(4, dtype=torch.bool)) == order[0]


@torch.no_grad()
def test_states_match_stock_gpt2(model):
    """We run the sentences in batches of one length. Each must get its own average back."""
    tokenizer, _ = core.load()
    states = w19.other_inputs()["states"].flatten(0, 1)
    rows = topics.sentences()
    for index in (0, 1234, 3599):
        tokens = torch.tensor([[tokenizer.bos_token_id, *tokenizer(rows[index].text).input_ids]])
        stock = model(tokens, output_hidden_states=True).hidden_states[8][0, 1:]
        stock = (stock - stock.mean(-1, keepdim=True)).mean(0)
        assert_close(states[index], stock, atol=1e-3, rtol=1e-3)


# The guide


def guide() -> str:
    """The W19 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W19"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W19")
    text, printed = guide(), w19.summary(result)
    probes, gaps = result["probes"], result["on the new topic"]
    few, many = (result["coin flips"][count] for count in ("10", "20"))
    fires = result["example"]["fires"]
    feature, state, planned = (
        probes[name] for name in ("one feature", "state", "state, difference of means")
    )
    lead, rival, small = (
        gaps[name]
        for name in (
            "state minus feature",
            "embeddings minus feature",
            "768 features minus 24,576",
        )
    )

    ahead, interval = w19.show(lead, "+").split("% ")

    def mean(row):
        return w19.percent(row["mean"])

    quotes = [
        f"number {result['example']['feature']}",
        f"fires in {fires[0]['with the property']['sentences']} of 60 plural sentences",
        f"in {fires[0]['without it']['sentences']} of 60 singular ones",
        f"fires in {fires[1]['with the property']['sentences']} of 60 sentences about *men",
        f"in {fires[2]['with the property']['sentences']} of 60 about *cars",
        *(
            f"| {label} | {w19.show(probes[name]['same'])} | {bold}{w19.show(probes[name]['new'])}"
            for label, name, bold in (
                ("One feature", "one feature", "**"),
                ("Probe on the state", "state", "**"),
                ("Probe on the average word embedding", "word embeddings", ""),
            )
        ),
        f"leads by {ahead.lstrip('+')} points {interval}",
        f"beats the feature for {rival['higher']} of 10",
        f"in {few['hits']} of {few['flips']} tries",
        f"in {many['hits']} of {many['flips']}",
        f"{w19.show(result['perfect features']['fail later though they passed'])} still fall",
        f"the feature gets {w19.show(feature['two topics'])}",
        f"That gets {w19.show(probes['20 features']['new'])} on a new topic",
        f"the same search gets {w19.show(result['one feature of 768'])}",
        f"better for {small['higher']} of the ten properties",
        f"{mean(planned['same'])} against {mean(feature['same'])}",
        f"won on a new one, {mean(planned['new'])}",
        f"the feature gets {mean(feature['third topic'])} and ridge {mean(state['third topic'])}",
        f"past tense gets {w19.percent(result['properties']['past tense']['new topic'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)|\[[^\]]*\d\]", "\n".join(quotes)))
    assert not [number for number in numbers if number not in printed]
    close = [
        name for name, row in result["properties"].items() if row["state"] - row["new topic"] < 0.02
    ]
    assert close == ["past tense", "French"]  # "only by a point"
    assert lead["higher"] == 10 and few["a line in the state"] == many["a line in the state"] == 1
    assert result["properties"]["first person"]["fires"]["without it"]["mostly on"] == " she"


def test_guide_shows_the_saved_sentences():
    for row in core.saved("W19")["example"]["sentences"]:
        assert f"*{row['text']}*" in guide()


def test_the_mistake_does_what_the_guide_says(model):
    result = w19.experiment(separates=broken(), draws=2, flips=30)
    for row in result["coin flips"].values():
        assert row["hits"] == row["flips"]
        assert round(row["features found"], -3) == 24000
    assert "about 24,000 features" in guide()
    assert w19.draw(core.readable(result)).axes
