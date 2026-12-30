"""Compare W20 with direct counts, wrong answers and its saved result."""

import re
from statistics import median
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from matplotlib.text import Annotation
from torch.testing import assert_close

from . import course_text, w20
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w20.BROKEN), namespace)  # noqa: S102
    return namespace["broken_both_ways"]


# The exercise


def right(*args):
    return w20.both_ways(*args)


def with_sets(old, old_word, new, new_word, k=10):
    """One feature at a time, with plain Python sets."""
    rates, shares = [], []
    for feature in range(old.shape[1]):
        strongest = old[:, feature].argsort(descending=True)[:k]
        words = set(old_word[strongest].tolist())
        predicted = torch.tensor([word in words for word in new_word.tolist()])
        fires = new[:, feature] > 0
        rates.append(fires[predicted].double().mean().item())
        shares.append(predicted[fires].double().mean().item())
    return [rates, shares]


def with_isin(old, old_word, new, new_word, k=10):
    predicted = torch.stack(
        [torch.isin(new_word, old_word[column.topk(k).indices]) for column in old.T], dim=1
    ).double()
    fires = (new > 0).double()
    right = (predicted * fires).sum(0)
    return right / predicted.sum(0), right / fires.sum(0)


@pytest.mark.parametrize("answer", [w20.both_ways, with_sets, with_isin])
def test_check_accepts_correct_answers(answer):
    w20.check(answer)


def with_argsort(old, old_word, new, new_word, k=10):
    shown = old_word[old.argsort(dim=0, descending=True)[:k]]
    predicted = (new_word[:, None, None] == shown).any(1)
    right = (predicted & (new > 0)).sum(0)
    return right / predicted.sum(0), right / (new > 0).sum(0)


def test_every_sort_finds_the_same_strongest_examples():
    """Among silent places the order is arbitrary, so each feature fires at least `k` times."""
    w20.check(with_argsort)
    for seed, rows, vocabulary, k in ((1, (24, 24), 7, 3), (3, (70, 60), 40, 10)):
        assert (w20.small_text(seed, rows, vocabulary)[0] > 0).sum(0).min() >= k


def words_of_the_wrong_text(old, old_word, new, new_word, k):
    word = new_word if len(old_word) <= len(new_word) else old_word
    return right(old, word, new, new_word, k)


def every_word_once(old, old_word, new, new_word, k):
    rates, shares = [], []
    for before, after in zip(old.T, new.T, strict=True):
        described = set(old_word[before.topk(k).indices].tolist())
        firing = set(new_word[after > 0].tolist())
        rates.append(len(described & firing) / len(described & set(new_word.tolist())))
        shares.append(len(described & firing) / len(firing))
    return rates, shares


def one_list_for_all(old, old_word, new, new_word, k):
    predicted = torch.isin(new_word, old_word[old.topk(k, dim=0).indices])[:, None]
    fires = new > 0
    hits = (predicted & fires).sum(0)
    return hits / predicted.sum(0), hits / fires.sum(0)


def share_of_the_strength(old, old_word, new, new_word, k):
    predicted = (new_word[:, None, None] == old_word[old.topk(k, dim=0).indices]).any(1)
    return right(old, old_word, new, new_word, k)[0], (new * predicted).sum(0) / new.sum(0)


def with_other_k(other):
    return lambda old, old_word, new, new_word, k: right(old, old_word, new, new_word, other(k))


def only_above(strength):
    return lambda old, old_word, new, new_word, k: right(
        old, old_word, new * (new > strength), new_word, k
    )


def in_one_byte(old, old_word, new, new_word, k):
    return right(old, old_word.byte(), new, new_word.byte(), k)


def changes_its_input(old, old_word, new, new_word, k):
    answer = right(old, old_word, new, new_word, k)
    new.clamp_(max=1)
    old -= 1
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "only looked where the feature fires"),
        (lambda *args: right(*args)[::-1], "swapped"),
        (words_of_the_wrong_text, "`old_word`"),
        (every_word_once, "every appearance"),
        (
            lambda old, old_word, new, new_word, k: right(new, new_word, new, new_word, k),
            "old text",
        ),
        (
            lambda old, old_word, new, new_word, k: right(old, old_word, old, old_word, k),
            "new text",
        ),
        (with_other_k(lambda k: 1), "For k = 3 you used 1"),
        (with_other_k(lambda k: 10), "For k = 3 you used 10"),
        (with_other_k(lambda k: k + 1), "you used 4"),
        (with_other_k(lambda k: min(k, 5)), "For k = 10 you used 5"),
        (
            lambda old, old_word, new, new_word, k: right(
                old, old_word, (new >= 0).float(), new_word, k
            ),
            "0 means that the feature is silent",
        ),
        (only_above(0.1), "even a weak one"),
        (only_above(0.01), "even a weak one"),
        (only_above(1e-4), "even a weak one"),
        (in_one_byte, "rate is off"),
        (one_list_for_all, "own words"),
        (share_of_the_strength, "second rate"),
        (lambda *args: [100 * part for part in right(*args)], "percentages"),
        (lambda *args: [part.mean() for part in right(*args)], "one number per feature"),
        (lambda *args: right(*args)[0], "two tensors"),
        (changes_its_input, "changed one of its inputs"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w20.check(mistake)


# The experiment


def test_rank_counts_from_the_strongest_in_each_group():
    group = torch.tensor([4, 1, 4, 4, 1])
    strength = torch.tensor([0.5, 2.0, 3.0, 1.0, 5.0])
    assert course_text.rank(group, strength).tolist() == [2, 1, 0, 1, 0]


@pytest.mark.parametrize("answer", [w20.both_ways, with_sets, with_isin])
def test_describe_counts_what_we_planted(answer):
    """Feature 0 fires on every 7, feature 1 on every fourth 7 and on every 3, feature 2 on 5s.
    Every answer that the check accepts has to work in the experiment too."""
    words = torch.arange(1200) % 10
    place = torch.arange(1200)
    sevens, threes, fives = (place[words == word] for word in (7, 3, 5))
    parts = [
        (sevens, 0, 2.0 + sevens / 1200),
        (sevens[::4], 1, 5.0 + sevens[::4] / 1200),
        (threes, 1, 0.1 + threes / 12000),
        (fives, 2, 1.0 + fives / 1200),
    ]
    fired = course_text.Firings(
        torch.cat([word for word, _, _ in parts]),
        torch.cat([torch.full_like(word, feature) for word, feature, _ in parts]),
        torch.cat([strength for _, _, strength in parts]),
    )
    found = w20.describe(answer, words, fired, 4)
    assert found.feature.tolist() == [0, 1, 2] and found.word.tolist() == [7, 7, 5]
    assert_close(found.rate, torch.tensor([1, 0.25, 1]))
    assert_close(found.share, torch.tensor([1, 0.2, 1]))
    assert_close(found.direct, torch.stack([found.rate, found.share], dim=1))
    assert_close(found.others, torch.tensor([0, 60 / 540, 0]))
    rates = w20.two_rates(found)
    assert rates["features"] == 3 and rates["words"] == 2
    assert rates["word makes it fire"] == 1
    assert rates["over words"]["word makes it fire"] == pytest.approx((1 + 0.625) / 2)


def test_pieces_of_the_pages_stay_the_same():
    try:
        pieces = course_text.windows(6)
    except OSError:
        pytest.skip("GPT-2's tokenizer is not in the local cache")
    assert pieces.shape == (6, 1 + course_text.LENGTH)
    assert_close(course_text.windows(4), pieces[:4])
    assert (pieces[:, 0] == 50256).all()
    assert_close(course_text.words(6).view(6, -1), pieces[:, 1:])


def test_a_new_edition_of_the_pages_changes_nothing(monkeypatch):
    """We read the saved pieces, not the pages."""
    try:
        before = course_text.windows(6)
    except OSError:
        pytest.skip("GPT-2's tokenizer is not in the local cache")
    monkeypatch.setattr(course_text, "PAGES", ())
    course_text.windows.cache_clear()
    assert_close(course_text.windows(6), before)
    assert len(course_text.windows()) == course_text.COUNT
    with pytest.raises(ValueError, match="We saved 384 pieces"):
        course_text.windows(course_text.COUNT + 1)


# The guide


def test_the_interval_draws_whole_words():
    """99 features of one word are one witness, not 99."""
    words = torch.tensor([7] * 99 + [8])
    found = w20.middle((words == 8).float(), words)
    assert found["mean"] == pytest.approx(0.01) and found["median"] == 0
    assert found["interval"] == found["interval of the median"] == [0, 1]


def guide() -> str:
    """The W20 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W20"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W20")
    text, printed, percent = guide(), w20.summary(result), w20.percent
    rate, share = result["word makes it fire"], result["firing is the word"]
    shown, every = result["example"], result["described features"]
    the, sample = result["features that share a word"][" the"], result["a random sample predicts"]
    once = result["every word counted once"]
    names = {
        10: "10 to 19 times",
        20: "20 to 49 times",
        50: "50 to 199 times",
        200: "200 to 999 times",
        1000: "1,000 times or more",
    }

    def rates(row):
        return f"{row['firing is the word']:.1%} | {row['word makes it fire']:.1%} |"

    low, high = (percent(one) for one in rate["interval of the median"])
    quotes = [
        f"{result['words in each half']:,} words",
        f"So the {percent(rate['median'])} hangs on a few common words",
        f"its 95% interval goes from {low} to {high}",
        f"{result['one-word features']['features']} features",
        f"{result['one-word features']['words']} different words",
        f"| Every feature once | {share['median']:.1%} | **{rate['median']:.1%}** |",
        f"| Every word once | {once['firing is the word']:.1%} | **{once['word makes it fire']:.1%}** |",
        *(
            f"| {names[row['appearances'][0]]} | {row['features']} | {row['words']} | {rates(row)}"
            for row in result["by how common the word is"]
        ),
        (
            f"{the['features']} features show *the* ten times, and on an average *the* "
            f"{the['number that fire']:.1f} of them fire"
        ),
        f"off by {100 * sample['mean error']:.0f} points on average",
        (
            f"{shown['firings in new text']} times in the new text, and "
            f"{shown['of these it fires on']} of these are on *and*"
        ),
        (
            f"*And* appears {shown['word in new text']} times there, and the feature fires on the "
            f"same {shown['of these it fires on']}"
        ),
        f"feature {shown['feature']}",
        f"{every['features']:,} features",
        f"a listed word makes the median feature fire {every['word makes it fire']:.1%}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    answers = text[text.index("```bash") :]
    rare = result["by how common the word is"][0]
    known = printed + "".join(web_text(percent)) + percent(rare["word makes it fire"]) + "1%"
    assert not [one for one in re.findall(r"\d+(?:\.\d+)?%", answers) if one not in known]
    # The second exercise asks what the word before brings, so this printout doesn't tell.
    assert "come after" not in printed and "the one before" not in printed


def test_commonness_median_keeps_the_tenths_of_a_point():
    """For 50–199 places the dots identify integer counts and show why 40% is misleading."""
    result = core.saved("W20")
    dots = result["dots"]
    pairs = zip(dots["appearances"], dots["word makes it fire"], strict=True)
    rates = []
    for places, rate in pairs:
        if 50 <= places < 200:
            exact = round(rate * places) / places
            assert round(exact, 3) == rate
            rates.append(exact)
    value = median(rates)
    assert f"{value:.0%}" == "41%" and f"{round(value, 3):.0%}" == "40%"
    for text in (w20.summary(result), guide()):
        row = next(line for line in text.splitlines() if "50 to 199 times" in line)
        assert f"{value:.1%}" in row


def web_text(percent) -> list[str]:
    course, web = core.saved("W20_models")["web text"]["features that qualify in both"].values()
    first, second = (
        [one["word makes it fire"], one["over words"]["word makes it fire"]]
        for one in (course, web)
    )
    return [
        f"{web['features']} of the features pass our rules on web text",
        f"the median falls from {percent(first[0])} here to {percent(second[0])} there",
    ]


def test_guide_quotes_the_web_text():
    assert not [quote for quote in web_text(w20.percent) if quote not in guide()]


def test_guide_shows_the_saved_examples():
    shown, text = core.saved("W20")["example"], guide()
    for example in shown["ten strongest"]:
        assert example in text


def test_the_mistake_does_what_the_guide_says():
    """Scoring the new text's own strongest examples makes every such description look perfect."""
    try:
        words, states = course_text.words(48), course_text.states(48)
        fired = course_text.firings(states, 24576)
    except OSError:
        pytest.skip("GPT-2 or the dictionaries are not in the local cache")
    found = w20.two_rates(w20.describe(broken(), words, fired, 24576))
    assert found["features"] > 50
    assert found["word makes it fire"] == found["firing is the word"] == 1
    assert "Both medians become 100%" in guide()


def test_the_saved_result_can_be_drawn():
    assert w20.draw(core.saved("W20")).axes


def test_rates_that_finish_together_have_separate_labels():
    result = core.saved("W20")
    last = result["by how common the word is"][-1]
    last["word makes it fire"] = last["firing is the word"] = 1.0
    texts = w20.draw(result).axes[0].texts
    labels = [text for text in texts if "Median feature" in text.get_text()]
    assert len(labels) == 2
    assert isinstance(labels[0], Annotation) and isinstance(labels[1], Annotation)
    assert abs(labels[0].xy[1] - labels[1].xy[1]) >= 0.3
