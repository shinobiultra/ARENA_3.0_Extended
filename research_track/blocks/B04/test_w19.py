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
    return namespace["broken_find_feature"]


# The exercise


def with_lists(codes, labels):
    """No tensors at the end, and a t statistic instead of the clarity."""
    having, lacking = codes[labels].T.tolist(), codes[~labels].T.tolist()
    pairs = zip(having, lacking, strict=True)
    perfect = [min(one) > max(two) or max(one) < min(two) for one, two in pairs]
    one, two = codes[labels].double(), codes[~labels].double()
    error = (one.var(0) / len(one) + two.var(0) / len(two)).sqrt() + 1e-9
    clarity = ((one.mean(0) - two.mean(0)) / error).abs().tolist()
    allowed = [index for index, good in enumerate(perfect) if good] or range(len(perfect))
    return [perfect, max(allowed, key=clarity.__getitem__)]


def with_pairs(codes, labels):
    gaps = codes[labels][:, None] - codes[~labels]
    perfect = (gaps > 0).all((0, 1)) | (gaps < 0).all((0, 1))
    variance = codes[labels].var(0) + codes[~labels].var(0) + 1e-12
    clarity = gaps.mean((0, 1)) ** 2 / variance
    return perfect, torch.where(perfect | ~perfect.any(), clarity, -1).argmax()


@pytest.mark.parametrize("answer", [w19.find_feature, with_lists, with_pairs])
def test_check_accepts_correct_answers(answer):
    w19.check(answer)


def right(codes, labels):
    return w19.find_feature(codes, labels)


def finds(rule):
    """An answer that finds features by another rule and picks the right one."""
    return lambda codes, labels: (rule(codes, labels), right(codes, labels)[1])


def picks(rule):
    """An answer that finds the right features and picks one by another rule."""

    def answer(codes, labels):
        perfect = right(codes, labels)[0]
        having, lacking = codes[labels], codes[~labels]
        return perfect, int(rule(perfect, having, lacking).argmax())

    return answer


def distance(having, lacking):
    return having.mean(0) - lacking.mean(0)


def spread(having, lacking):
    return (having.var(0) + lacking.var(0)).sqrt() + 1e-6


def loudest_if_none(found, having, lacking):
    """Forgets the spread when no feature separates the sentences."""
    gap = distance(having, lacking).abs()
    return gap / spread(having, lacking) * found if found.any() else gap


def no_spread_no_score(found, having, lacking):
    """Gives 0 to a feature without any spread, though nothing could be clearer."""
    clarity = distance(having, lacking).abs() / (having.var(0) + lacking.var(0)).sqrt()
    return clarity.nan_to_num(0, posinf=0) * (found | ~found.any())


def averages(codes, labels):
    having, lacking = codes[labels], codes[~labels]
    return distance(having, lacking).abs() > having.std(0) + lacking.std(0)


def on_or_off(codes, labels):
    on = codes > 0
    first = on[labels].all(0) & ~on[~labels].any(0)
    return first | (on[~labels].all(0) & ~on[labels].any(0))


def feature_by_feature(codes, labels):
    columns = range(codes.shape[1])
    found = [right(codes[:, [column]], labels)[0] for column in columns]
    return torch.cat(found), right(codes, labels)[1]


def changes_its_input(codes, labels):
    answer = right(codes, labels)
    codes -= codes.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "silent feature"),
        (finds(lambda c, y: broken()(c, y)[0] & c.any(0)), "same strength"),
        (finds(lambda c, y: c[y].amin(0) > c[~y].amax(0)), "both directions"),
        (finds(averages), "not their averages"),
        (finds(lambda c, y: c[y].amax(0) != c[~y].amax(0)), "wrong side"),
        (finds(on_or_off), "always fires more strongly"),
        (finds(lambda c, y: right(torch.where(c < 0.01, 0, c), y)[0]), "very weakly"),
        (finds(lambda c, y: ~right(c, y)[0]), "always fires more strongly"),
        (lambda c, y: right(c, torch.arange(len(y)) < y.sum()), "any order"),
        (lambda c, y: right(c, torch.arange(len(y)) < 10), "always fires more strongly"),
        (lambda c, y: right(c, y)[0], "two things"),
        (lambda c, y: (right(c, y)[0].nonzero()[:, 0], 0), "True or False per feature"),
        (lambda c, y: (right(c, y)[0],) * 2, "Pick one feature"),
        (picks(lambda found, one, two: distance(one, two).abs() * found), "loudest"),
        (
            picks(lambda found, one, two: distance(one, two).abs() / spread(one, two)),
            "if there are any",
        ),
        (picks(lambda found, one, two: distance(one, two) / spread(one, two) * found), "sign"),
        (
            picks(lambda found, one, two: distance(one, two).abs() / spread(one, two) * found),
            "If no feature",
        ),
        (picks(loudest_if_none), "still divide the distance"),
        (picks(no_spread_no_score), "no spread"),
        (feature_by_feature, "too slow"),
        (changes_its_input, "changed its input"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w19.check(mistake)


def test_check_wants_the_square_root_of_the_summed_variances():
    def answer(codes, labels):
        perfect = right(codes, labels)[0]
        having, lacking = codes[labels], codes[~labels]
        clarity = distance(having, lacking).abs() / (having.std(0) + lacking.std(0) + 1e-6)
        return perfect, int((clarity * perfect if perfect.any() else clarity).argmax())

    with pytest.raises(AssertionError, match="summed variances"):
        w19.check(answer)


# The sentences


def test_the_target_is_the_only_plural_noun():
    for topic in topics.PROPERTIES["plural"]:
        _, nouns, ends = topic.parts(False)
        assert not [part for part in nouns + ends if re.search(r"s\b", part)]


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


def test_best_columns_puts_perfect_ones_first_and_drops_silent_ones():
    codes = torch.tensor([[5.0, 9, 1, 0], [6, 1, 1, 0], [0, 2, 0.9, 0], [1, 0, 0.8, 0]])
    labels = torch.tensor([True, True, False, False])
    order = w19.best_columns(codes, labels).tolist()
    assert sorted(order) == [0, 1, 2] and order[2] == 1


@pytest.fixture(scope="module")
def plural(model):
    """GPT-2 on the 360 sentences about the plural, which is enough to test the machinery."""
    with torch.no_grad():
        tokens = w19.read([row.text for row in topics.sentences() if row.property == "plural"])
        codes = w19.average_codes(tokens, 24576)
        return codes, w19.other_inputs(tokens)


@torch.no_grad()
def test_states_match_stock_gpt2(model, plural):
    """We run the sentences in batches of one length. Each must get its own average back."""
    tokenizer, _ = core.load()
    states = plural[1]["states"][0]
    texts = [row.text for row in topics.sentences() if row.property == "plural"]
    for index in (0, 123, 359):
        tokens = torch.tensor([[tokenizer.bos_token_id, *tokenizer(texts[index]).input_ids]])
        stock = model(tokens, output_hidden_states=True).hidden_states[8][0, 1:]
        stock = (stock - stock.mean(-1, keepdim=True)).mean(0)
        assert_close(states[index], stock, atol=1e-3, rtol=1e-3)


@torch.no_grad()
def test_the_experiment_takes_any_answer_that_the_check_accepts(plural):
    codes, inputs = plural[0][0], {name: rows[0] for name, rows in plural[1].items()}
    ours, lists = (w19.study(one, codes, inputs, draws=2) for one in (w19.find_feature, with_lists))
    for key, value in ours.items():
        assert_close(torch.as_tensor(lists[key]), torch.as_tensor(value))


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
    lead, rival = gaps["state minus feature"], gaps["embeddings minus feature"]

    other = result["the same search in"]
    drawn = other["24,576 random directions"]
    behind, low, high = re.findall(r"[-+]\d+", w19.show(drawn["minus feature"], "+"))
    ahead, interval = w19.show(lead, "+").split("% ")

    def mean(row):
        return w19.percent(row["mean"])

    example, perfect = result["example"], result["perfect features"]
    frames, plural = example["in the same frames"], result["properties"]["plural"]
    quotes = [
        f"In {example['picked']} of {result['draws']} tries",
        f"number {example['feature']}",
        f"fires in {fires[0]['with the property']['sentences']} of 60 plural sentences",
        f"in {fires[0]['without it']['sentences']} of 60 singular ones",
        f"ranks {mean(feature['new'])} of the pairs from a new topic correctly",
        f"the probe on the state {mean(state['new'])}",
        (
            f"For the plural alone it's {w19.percent(plural['new topic'])} against "
            f"{w19.percent(plural['state'])}"
        ),
        f"What we pick there gets {w19.percent(example['from each topic']['animals'])} on average",
        f"gets {w19.percent(example['on the other topics']['feature'])}, because",
        f"only {mean(other['768 of the 24,576']['same'])} on the same topic, too",
        f"the probe on the state gets {w19.percent(example['on the other topics']['state'])}.",
        *(
            f"| {label} | {w19.show(row['same'])} | {bold}{w19.show(row['new'])}{bold} |"
            for label, row, bold in (
                ("One feature of 24,576", feature, "**"),
                ("A random direction, picked the same way", drawn, ""),
                ("One feature of 3,072", other["3,072 features"], ""),
                ("One feature of 768", other["768 features"], ""),
                ("Probe on the state", state, "**"),
            )
        ),
        f"embedding gets {mean(probes['word embeddings']['new'])} and",
        f"with the property, the average is {mean(other['fires more with it']['new'])}",
        f"only {behind.lstrip('-')} points behind, with an interval from {low} to {high},",
        f"768 random features of the large one get {mean(other['768 of the 24,576']['new'])}",
        f"leads by {ahead.lstrip('+')} points {interval}",
        f"beats the feature for {rival['higher']} of 10",
        f"in {few['hits']} of {few['flips']} tries",
        f"With {result['labels']}, it was {many['hits']} of {many['flips']}",
        f"In {perfect['searches without one']} of our {perfect['searches']} searches",
        f"{w19.show(perfect['fail later though they passed'])} still fall",
        f"the feature gets {w19.show(feature['two topics'])}",
        f"20 best features: {w19.show(probes['20 features']['new'])}",
        f"on the same topic ({mean(planned['same'])})",
        f"the feature gets {mean(feature['third topic'])} and ridge {mean(state['third topic'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)|\[[^\]]*\d\]", "\n".join(quotes)))
    assert not [number for number in numbers if number not in printed]
    assert lead["higher"] == 10 and few["a line in the state"] == many["a line in the state"] == 1
    assert result["properties"]["first person"]["fires"]["without it"]["mostly on"] == " she"
    # "on all ten animals in every frame, and on no person or object"
    assert [row["fires"] for row in frames] == [30, 0, 0]
    assert not any(row["with the property"]["sentences"] for row in fires[1:])
    assert min(example["from each topic"], key=example["from each topic"].get) == fires[0]["topic"]
    # "we can't tell the two apart", "Smaller dictionaries travel better", "Most of what it finds"
    gaps = {name: row["minus feature"]["interval"] for name, row in other.items()}
    assert gaps["24,576 random directions"][0] < 0 < gaps["24,576 random directions"][1]
    assert min(gaps[f"{width} features"][0] for width in ("3,072", "1,536", "768")) > 0
    assert gaps["768 of the 24,576"][1] < 0 < gaps["fires more with it"][0]
    assert drawn["same"]["mean"] < feature["same"]["mean"] - 0.05  # "they do worse"
    assert drawn["new"]["mean"] - 0.5 > 0.8 * (feature["new"]["mean"] - 0.5)


def test_guide_shows_the_saved_sentences():
    for row in core.saved("W19")["example"]["sentences"]:
        assert f"*{row['text']}*" in guide()


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(plural):
    codes, inputs = plural
    for count in (10, 20):
        row = w19.coin_flips(broken(), codes, inputs["states"], count, flips=30)
        assert row["hits"] == row["flips"]
        assert round(row["features found"], -3) == 24000
    assert "about 24,000 features" in guide()
    truth, same = w19.TRUTH.repeat(w19.TOPICS), []
    for topic in range(w19.TOPICS):
        for order in w19.choices(10, topic) + topic * len(w19.TRUTH):
            train = order[:, :10].flatten()
            picks = [one(codes[0][train], truth[train])[1] for one in (broken(), w19.find_feature)]
            same.append(picks[0] == picks[1])
    assert sum(same) > 0.8 * len(same) and "Most searches still pick the same" in guide()
    result = core.saved("W19")
    for row in result["properties"].values():
        row["every perfect feature"] = {"0.50": 1.0}
    assert w19.draw(result).axes
