"""Compare W19's second exercise with a planted dictionary, wrong answers and its saved result."""

import re
from itertools import product
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import crossed, topics, w19, w19b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w19b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_what_helps"]


# The exercise


def right(*args):
    return w19b.what_helps(*args)


def with_a_loop(search, sample, scores):
    """The second sample first, and plain Python for the best feature."""
    found = [search(sample(0, 0, count)).tolist()[2] for count in (20, 100)]
    for cell in ((1, 0), (0, 1), (1, 1)):
        found.append(search(torch.cat([sample(*cell, 10), sample(0, 0, 10)]))[2].item())
    average = [sum(column) / 3 for column in scores.T.tolist()]
    return [*found, max(max(one, 1 - one) for one in average)]


def as_one_tensor(search, sample, scores):
    samples = [[(0, 0, 20)], [(0, 0, 100)]]
    samples += [[(0, 0, 10), (*cell, 10)] for cell in ((1, 0), (0, 1), (1, 1))]
    found = [search(*(sample(*one) for one in several))[2] for several in samples]
    return torch.stack([*found, (scores.mean(0) - 0.5).abs().max() + 0.5])


@pytest.mark.parametrize("answer", [w19b.what_helps, with_a_loop, as_one_tensor])
def test_check_accepts_correct_answers(answer):
    w19b.check(answer)


def with_scores(**new):
    """The right answer, except for the scores that `new` computes from the same arguments."""
    places = ("alike", "more", "scene", "words", "both", "best")

    def answer(*args):
        found = list(right(*args))
        for name, function in new.items():
            found[places.index(name)] = function(*args)
        return found

    return answer


def finds(*samples, topic=2):
    return lambda search, sample, scores: search(*(sample(*one) for one in samples))[topic]


def chosen_without(*topics, tested_on=None):
    """The best feature for the other topics, scored on them or on `tested_on`."""
    kept = [topic for topic in range(3) if topic not in topics]

    def best(search, sample, scores):
        average = scores[kept].mean(0) - 0.5
        pick = average.abs().argmax()
        return 0.5 + average[pick].sign() * (scores[tested_on or kept, pick].mean() - 0.5)

    return best


def score_of_the_best(topic):
    def best(search, sample, scores):
        average = scores.mean(0) - 0.5
        pick = average.abs().argmax()
        return 0.5 + average[pick].sign() * (scores[topic, pick] - 0.5)

    return best


def changes_its_input(search, sample, scores):
    answer = right(search, sample, scores)
    scores[:] = torch.maximum(scores, 1 - scores)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "another feature in each topic"),
        (with_scores(alike=finds((0, 0, 20), topic=0)), "you scored topic 0"),
        (with_scores(more=finds((0, 0, 100), topic=1)), "you scored topic 1"),
        (with_scores(both=finds((0, 0, 20), (1, 1, 20))), "Hold the number of labels fixed"),
        (with_scores(more=finds((0, 0, 80))), "this search saw 80 labels"),
        (with_scores(more=finds((0, 0, 20))), "this search saw 20 labels"),
        (with_scores(both=finds((0, 0, 100), (1, 1, 100))), "this search saw 200 labels"),
        (
            with_scores(scene=finds((0, 0, 20), (0, 1, 20)), words=finds((0, 0, 20), (1, 0, 20))),
            "this search saw 40 labels",
        ),
        (with_scores(scene=finds((0, 0, 20), (1, 0, 20), topic=1)), "you scored topic 1"),
        (
            with_scores(both=finds((1, 0, 10), (0, 1, 10))),
            "a fair design, too.*topic 1's scene and topic 1's words",
        ),
        (
            with_scores(both=finds((0, 0, 6), (1, 0, 4), (0, 1, 4), (1, 1, 6))),
            "is off.*topic 1's scene and topic 1's words",
        ),
        (with_scores(words=finds((0, 1, 20))), "keep ten of the old labels"),
        (with_scores(words=finds((0, 0, 14), (0, 1, 6))), "mix half and half"),
        (with_scores(scene=finds((0, 0, 10), (1, 1, 10))), "keep the key words of topic 0"),
        (with_scores(words=finds((0, 0, 10), (1, 1, 10))), "keep the scene of topic 0"),
        (with_scores(scene=finds((0, 0, 10), (0, 1, 10))), "should change the scene, but"),
        (with_scores(both=finds((0, 0, 10), (2, 2, 10))), "Topic 2 is for the test"),
        (with_scores(scene=finds((0, 0, 10), (0, 0, 10))), "same sentences to `search` twice"),
        (with_scores(alike=finds((0, 0, 10), (0, 0, 10))), "same sentences to `search` twice"),
        (
            with_scores(scene=finds((0, 0, 10), (0, 1, 10)), words=finds((0, 0, 10), (1, 0, 10))),
            "You swapped the scene and the key words",
        ),
        (with_scores(alike=lambda search, sample, _: search(sample(0, 0, 20))), "one number"),
        (with_scores(alike=lambda search, sample, _: search(sample(0, 20, 0))), "in this order"),
        (with_scores(alike=lambda search, sample, _: search(sample(0, 0, 15))), "even number"),
        (with_scores(best=lambda *args: args[2].mean(0).max()), "as good as 0.9"),
        (with_scores(best=lambda *args: 1 - args[2].mean(0).min()), "Here the best one fires more"),
        (with_scores(best=chosen_without(2)), "without topic 2. It has to serve all three"),
        (with_scores(best=chosen_without(0)), "without topic 0"),
        (with_scores(best=chosen_without(2, tested_on=[0, 1, 2])), "without topic 2"),
        (with_scores(best=chosen_without(2, tested_on=[2])), "without topic 2"),
        (with_scores(best=chosen_without(1, 2)), "last score is off"),
        (with_scores(best=score_of_the_best(0)), "last score is off"),
        (
            with_scores(best=lambda *args: ((args[2] - 0.5).abs() + 0.5).mean(0).max()),
            "Average over the topics first",
        ),
        (with_scores(best=lambda *args: args[2].max()), "last score is off"),
        (
            with_scores(best=lambda *args: 1 - args[2][2, (args[2].mean(0) - 0.5).abs().argmax()]),
            "not its score on topic 2",
        ),
        (lambda *args: right(*args)[:5], "Return six scores"),
        (changes_its_input, "changed `scores`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w19b.check(mistake)


# The sentences


def test_the_crossed_sentences_mix_two_topics():
    """The scene keeps its own starts or ends, and the key words come from the other topic."""
    assert len(crossed.texts()) == len(crossed.NAMES) * crossed.ROWS == 4800
    for scene, words in crossed.CROSSED:
        texts = crossed.sentences("plural", scene, words)
        own, other = (topics.PROPERTIES["plural"][one] for one in (scene, words))
        assert len(texts) == len(set(texts)) == 2 * crossed.COUNT
        for place, text in enumerate(texts):
            label = place < crossed.COUNT
            starts, nouns, ends = other.parts(label)
            starts, _, ends = own.parts(label)
            assert text in {" ".join(parts) for parts in product(starts, nouns, ends)}


def test_each_property_has_its_sentences_where_we_look_for_them():
    texts = crossed.texts()[crossed.NAMES.index("first person") * crossed.ROWS :]
    pronouns = (("I", "she"), ("we", "they"), ("me", "him"))
    for scene, words in product(range(3), repeat=2):
        for draw, count in ((0, 10), (3, 20)):
            for row in w19b.rows_of(scene, words, draw, count).tolist():
                word = pronouns[words][not crossed.LABELS[row]]
                assert re.search(rf"\b{word}\b", texts[row]), (scene, words, texts[row])


def test_samples_are_balanced_and_nested():
    small, large = w19b.rows_of(1, 1, 3, 20), w19b.rows_of(1, 1, 3, 100)
    assert set(small.tolist()) < set(large.tolist()) and len(large.unique()) == 100
    assert ((small >= 120) & (small < 240)).all()
    for rows in (small, w19b.rows_of(0, 1, 3, 10), w19b.rows_of(2, 0, 0, 40)):
        assert crossed.LABELS[rows].sum() == len(rows) / 2 and len(rows.unique()) == len(rows)
    with pytest.raises(ValueError, match="only wrote 40"):
        w19b.rows_of(0, 1, 0, 100)


@torch.no_grad()
def test_the_saved_strengths_are_those_of_gpt2():
    some = range(0, 600, 60)
    try:
        fresh = w19.per_sentence(w19.read([crossed.texts()[row] for row in some]), 24576)
    except OSError:
        pytest.skip("GPT-2 or the dictionaries are not in the local cache")
    saved = next(crossed.strengths())[some]
    assert_close(saved, fresh, atol=2e-3, rtol=2e-3)


# The experiment


def test_ranks_give_the_same_auc_as_counting_pairs():
    generator = torch.Generator().manual_seed(0)
    one = w19b.Property(torch.randint(5, (crossed.ROWS, 8), generator=generator).float())
    labels = torch.rand(3, 120, generator=generator) < 0.4
    own = one.columns[: crossed.UNCROSSED].split(120)
    counted = [w19.auc(rows, label) for rows, label in zip(own, labels, strict=True)]
    assert_close(one.score_all(labels), torch.stack(counted))


@pytest.fixture(scope="module")
def planted():
    """Feature 0 knows the property. Features 1 to 3 know the key words of one topic each, and
    features 4 to 6 the property in one scene. They are clearer than feature 0."""
    generator = torch.Generator().manual_seed(0)
    columns = torch.zeros(crossed.ROWS, 7)
    columns[:, 0] = crossed.LABELS * (1 + 0.5 * torch.rand(crossed.ROWS, generator=generator))
    for scene, words in product(range(3), repeat=2):
        first = crossed.first_row(scene, words)
        half = 60 if scene == words else crossed.COUNT
        columns[first : first + half, 1 + words] = 5
        columns[first : first + half, 4 + scene] = 5 + 0.1 * torch.rand(half, generator=generator)
    return columns


def test_the_search_only_fails_if_a_narrow_feature_fits_every_label(planted):
    """Here a feature can know the key words, or the scene. So you need both to rule both out."""
    everything = w19b.Property(planted)
    assert everything.helps(w19b.what_helps, (0, 1, 2), 0) == [0.5, 0.5, 0.5, 0.5, 1, 1]
    words = w19b.Property(planted[:, :4])  # without the features that know a scene
    for order in ((0, 1, 2), (2, 0, 1), (1, 0, 2)):
        assert words.helps(w19b.what_helps, order, 1) == [0.5, 0.5, 0.5, 1, 1, 1]
    scenes = w19b.Property(planted[:, [0, 4, 5, 6]])
    assert scenes.helps(w19b.what_helps, (0, 1, 2), 1) == [0.5, 0.5, 1, 0.5, 1, 1]
    assert everything.best_elsewhere() == 1


def test_sentences_with_one_key_word_share_a_meaningless_label():
    words = w19b.key_words()
    assert words.shape == (8, 3, 120)
    generator = torch.Generator().manual_seed(0)
    for rows in words:
        for row, fake in zip(rows, w19b.meaningless(rows, generator), strict=True):
            shares = torch.stack([fake[row == one].float().mean() for one in row.unique()])
            assert ((shares == 0) | (shares == 1)).all()
            assert shares.sum() == len(shares) // 2


def test_the_same_text_never_has_two_numbers():
    """ "The station is closed" stands in a question and in an answer. There the start is the word."""
    own = [one for one in topics.sentences() if one.property in crossed.NAMES]
    seen = {}
    for sentence, word in zip(own, w19b.key_words().flatten().tolist(), strict=True):
        topic = topics.PROPERTIES[sentence.property][sentence.topic]
        slot = 0 if topic.middles == topic.other_middles else 1
        parts = topic.parts(True)[slot] + topic.parts(False)[slot]
        assert parts[word] in sentence.text
        key = sentence.property, sentence.topic, parts[word]
        assert seen.setdefault(key, word) == word
    assert len(seen) == sum(len(row.unique()) for rows in w19b.key_words() for row in rows)


@torch.no_grad()
def test_you_can_try_your_own_nouns(capsys):
    try:
        w19.try_nouns("whales, dragons cars")
    except OSError:
        pytest.skip("GPT-2 or the dictionaries are not in the local cache")
    whales, dragons, cars = capsys.readouterr().out.splitlines()
    assert "whales" in whales and "fires in 6 of 6" in whales and "fires in 6 of 6" in dragons
    assert "fires in 0 of 6" in cars
    assert core.saved("W19")["example"]["feature"] == w19b.FEATURE


def test_the_mistake_flatters_every_feature():
    """The best feature for each topic beats one feature for all."""
    scores = torch.rand(3, 50, generator=torch.Generator().manual_seed(1))
    best, same = (
        one(lambda *_: torch.zeros(3), lambda *_: None, scores)[-1]
        for one in (broken(), w19b.what_helps)
    )
    assert best > same


def test_the_saved_result_can_be_drawn():
    result = core.saved("W19b")
    assert w19b.draw(result).axes
    for row in result["features"]["scores"].values():  # an answer that finds nothing
        row.update(mean=0.5, properties=dict.fromkeys(row["properties"], 0.5))
    assert w19b.draw(result).axes


# The guide


def guide() -> str:
    """The second exercise of W19, on one line."""
    week = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W19"))
    second = week.split("### Second exercise")[1]
    return " ".join(re.split(r"(?m)^### ", second)[0].split())


def mean(row):
    return w19.percent(row["mean"])


def points(row):
    """ "10 [+2, +20]", as the guide writes it."""
    return w19b.gain(row).lstrip("+")


def exact(row):
    """A gain with one decimal, as in "3.1 [+0.5, +6.0]"."""
    low, high = row["interval"]
    return f"{100 * row['mean']:.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W19b"), guide()
    scores, gains = (result["features"][name] for name in ("scores", "gains"))
    found, six = result["example"]["found"], result["gains of the other six properties"]
    alike, words = (found[name]["usual picks"] for name in (w19b.ALIKE, w19b.WORDS))
    several = result["20 features together"]
    grown = {
        name: 100 * (scores[w19b.WORDS]["properties"][name] - value)
        for name, value in scores[w19b.ALIKE]["properties"].items()
    }
    moved = {
        name: 100 * (scores[w19b.SCENE]["properties"][name] - value)
        for name, value in scores[w19b.ALIKE]["properties"].items()
    }
    quotes = [
        f"20 labels from one topic give {mean(scores[w19b.ALIKE])} for these eight",
        f"the feature gets {w19.show(scores[w19b.ALIKE])}",
        f"another scene brings {points(gains[w19b.SCENE]).replace(' ', ' points ', 1)}",
        f"(*Place name* is the exception, with {max(moved.values()):.0f}.)",
        f"Other key words bring {points(gains[w19b.WORDS])}",
        f"both together {points(gains[w19b.BOTH])}",
        f"The search picks {alike[0]['feature']} in {alike[0]['draws']} of 20 draws",
        f"In {words[0]['draws']} draws the search now finds {words[0]['feature']}, which",
        f"In {words[1]['draws']} it finds {words[1]['feature']}, which gets every pair",
        (
            f"Other words bring {grown['first person']:.0f} points for *first person* and "
            f"{grown['question']:.0f} for *question* (both orange)"
        ),
        f"For the other six it's {exact(six[w19b.WORDS]).replace(' ', ' on average ', 1)}, and",
        f"another scene brings them {exact(six[w19b.SCENE])}",
        f"Over the 20 draws that's {100 * found[w19b.WORDS]['mean on the third topic']:.0f}%",
        f"**{mean(scores[w19b.BEST])} is a ceiling",
        f"it's {w19.show(result['best on two topics, tested on the third'])}",
        f"still give {mean(result['best for meaningless labels'])}",
        f"{mean(several)} with a small probe on 20 features",
        f"usually returns feature {alike[0]['feature']}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert "The intervals cover the eight properties, or six where we leave two out" in text
    assert result["properties"] == 8 and len(w19b.CARRIERS) == 2
    # "A hundred bring nothing more"
    low, high = gains[w19b.MORE]["interval"]
    assert low < 0 < high
    # "It fires in all 60 sentences with *she* and in none with *I*. With *we* or *they*, ..."
    assert alike[0]["fires"] == [[0, 60], [0, 0], [0, 0]]
    # "... which fires on *she* and *they* but not on *him*"
    (_, she), (_, they), him = words[0]["fires"]
    assert she == 60 and they > 30 and him == [0, 0]
    assert words[1]["score on the third topic"] == 1
    # "ten sentences about work hardly change that"
    scene = found[w19b.SCENE]["usual picks"][0]
    assert scene["feature"] == alike[0]["feature"] and scene["draws"] >= 15
    # "Those six alone couldn't tell us which helps more."
    low, high = six["other key words minus another scene"]["interval"]
    assert low < 0 < high
    # "*Place name* is the exception"
    assert sorted(moved.values())[-2] < 4 < moved["place name"]
    # "Two properties carry the headline."
    rest = [value for name, value in grown.items() if name not in w19b.CARRIERS]
    assert min(grown[name] for name in w19b.CARRIERS) > 3 * max(rest)


def test_guide_shows_the_saved_sentences():
    for sentence in core.saved("W19b")["example"]["sentences"].values():
        assert f"*{sentence}*" in guide()


def test_guide_quotes_the_models():
    result, text = core.saved("W19_models"), guide()
    state, neurons = result["GPT-2's state"], result["neurons"]
    probe = neurons["GPT-2"]["plain probe"]
    bring = [
        points(row["gains"][w19b.WORDS]).replace(" ", " points ", 1) for row in neurons.values()
    ]
    second, third = (one.replace("points ", "") for one in bring[1:])
    more = {name: points(row["gains"][w19b.MORE]) for name, row in neurons.items()}
    drawn = state["24,576 random directions"]["scores"]
    chance = state["24,576 random directions"]["gains"][w19b.MORE]
    quotes = [
        f"labels get {mean(state['768 features']['scores'][w19b.ALIKE])} with a dictionary of only 768",
        f"and {mean(probe)} with the plain probe",
        f"bring {bring[0]} in GPT-2, but {second} in SmolLM2 and {third} in Qwen2.5",
        f"There, more labels bring {more['SmolLM2']} and {more['Qwen2.5']}",
        f"among random directions {points(chance)}",
        f"Random directions stay at {mean(drawn[w19b.ALIKE])}, with other words or without",
    ]
    assert mean(drawn[w19b.ALIKE]) == mean(drawn[w19b.WORDS])
    assert not [quote for quote in quotes if quote not in text]
    printed = w19b.summary(core.saved("W19b"))
    for row in (state["768 features"]["scores"][w19b.ALIKE], drawn[w19b.ALIKE], probe):
        assert w19.show(row) in printed
    # The run searches the same table as the notebook.
    ours = core.saved("W19b")["features"]["scores"]
    assert state["24,576 features"]["scores"] == ours
