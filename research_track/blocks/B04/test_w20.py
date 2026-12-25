"""Compare W20 with direct counts, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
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
        (lambda old, old_word, new, new_word, k: right(old, old_word, new, new_word, 1), "all `k`"),
        (
            lambda old, old_word, new, new_word, k: right(old, old_word, new, new_word, 10),
            "not ten",
        ),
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


def test_describe_counts_what_we_planted():
    """Feature 0 fires on every 7, feature 1 on every fourth 7 and on every 3, feature 2 on 5s."""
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
    found = w20.describe(w20.both_ways, words, fired, 4)
    assert found.feature.tolist() == [0, 1, 2] and found.word.tolist() == [7, 7, 5]
    assert_close(found.rate, torch.tensor([1, 0.25, 1]))
    assert_close(found.share, torch.tensor([1, 0.2, 1]))
    assert_close(found.direct, torch.stack([found.rate, found.share], dim=1))
    assert_close(found.others, torch.tensor([0, 60 / 540, 0]))


def test_pieces_of_the_pages_stay_the_same():
    try:
        pieces = course_text.windows(6)
    except OSError:
        pytest.skip("GPT-2's tokenizer is not in the local cache")
    assert pieces.shape == (6, 1 + course_text.LENGTH)
    assert_close(course_text.windows(4), pieces[:4])
    assert (pieces[:, 0] == 50256).all()
    assert_close(course_text.words(6).view(6, -1), pieces[:, 1:])


# The guide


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
    looser, pair = result["with a looser rule"], result["with the word before it"]
    names = {
        10: "10 to 19 times",
        20: "20 to 49 times",
        50: "50 to 199 times",
        200: "200 to 999 times",
        1000: "1,000 times or more",
    }
    quotes = [
        f"{result['words in each half']:,} words",
        f"fires on only {percent(rate['median'])} of its word's appearances",
        f"{percent(share['median'])} of its firings",
        *(
            f"| {names[row['appearances'][0]]} | {row['features']} | "
            f"{percent(row['firing is the word'])} | {percent(row['word makes it fire'])} | "
            f"{percent(loose)} |"
            for row, loose in zip(
                result["by how common the word is"],
                looser["by how common the word is"],
                strict=True,
            )
        ),
        *(
            f"| {int(width):,} | {row['features']} | {percent(row['firing is the word'])} | "
            f"{percent(row['word makes it fire'])} |"
            for width, row in result["by width"].items()
        ),
        (
            f"{the['features']} features show *the* ten times, and on an average *the* "
            f"{the['number that fire']:.1f} of them fire"
        ),
        f"to {percent(looser['word makes it fire'])} overall",
        f"right {percent(pair['pair makes it fire'])} of the time",
        f"covers only {percent(pair['firing is a pair'])} of the firings",
        f"off by {100 * sample['mean error']:.0f} points on average",
        (
            f"appears {shown['word in new text']} times and the feature fires on "
            f"{shown['of these it fires on']}"
        ),
        (
            f"{shown['word in new text after that word']} times, and the feature fires on "
            f"{shown['of those it fires on']}"
        ),
        f"feature {shown['feature']}",
        f"{every['features']:,} features",
    ]
    assert not [quote for quote in quotes if quote not in text]
    answers = text[text.index("```bash") :]
    assert not [one for one in re.findall(r"\d+(?:\.\d+)?%", answers) if one not in printed]


def test_guide_shows_the_saved_examples():
    shown, text = core.saved("W20")["example"], guide()
    for example in shown["ten strongest"]:
        assert example in text


def test_the_mistake_does_what_the_guide_says():
    """Scoring the new text's own strongest examples makes every such description look perfect."""
    try:
        result = w20.experiment(both_ways=broken(), count=96)
    except OSError:
        pytest.skip("GPT-2 or the dictionaries are not in the local cache")
    assert result["word makes it fire"]["median"] == 1
    assert result["firing is the word"]["median"] == 1
    assert "Both medians become 100%" in guide()
    assert w20.draw(core.readable(result)).axes
