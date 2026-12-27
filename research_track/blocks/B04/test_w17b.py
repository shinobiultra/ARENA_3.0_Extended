"""Test W17's second exercise with wrong answers, its copies, and every number in the guide."""

import json
import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import course_text, gpt2_samples, w16, w17, w17_layers, w17b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        dictionaries.dictionary(768)
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 or its dictionaries are not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w17b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_rival"]


# The exercise


def right(*given):
    return w17b.rival(*given)


def project(states, center, directions):
    return (states - center) @ directions.T @ directions + center


def widest(texts, count):
    return torch.linalg.svd(texts - texts.mean(0), full_matrices=False).Vh[:count]


def with_eigenvectors(states, elsewhere, copy, count):
    """The covariance's eigenvectors, and one copy after the other until the error is small enough."""
    center = elsewhere.double().mean(0)
    order = torch.linalg.eigh((elsewhere.double() - center).T.cov()).eigenvectors.flip(1).T
    budget = ((copy - states) ** 2).sum()
    number, same = 0, center.expand_as(states)
    while ((same - states) ** 2).sum() > budget:
        number += 1
        same = project(states.double(), center, order[:number])
    return [project(states.double(), center, order[:count]), same, torch.tensor(number)]


def by_bisection(states, elsewhere, copy, count):
    def error(number):
        return (made(number) - states).square().sum()

    def made(number):
        return project(states, elsewhere.mean(0), widest(elsewhere, number))

    low, high = 0, states.shape[1]
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (
            (low, middle) if error(middle) <= (copy - states).square().sum() else (middle, high)
        )
    return made(count), made(high), high


@pytest.mark.parametrize("answer", [w17b.rival, with_eigenvectors, by_bisection])
def test_check_accepts_correct_answers(answer):
    w17b.check(answer)


def first(rule):
    """The right second copy, next to another rule for the first."""
    return lambda *given: (rule(*given), *right(*given)[1:])


def number(shift):
    """The second copy keeps a few directions more or fewer."""

    def answer(states, elsewhere, copy, count):
        few, _, needed = right(states, elsewhere, copy, count)
        return few, right(states, elsewhere, copy, needed + shift)[0], needed + shift

    return answer


def compares_lengths(states, elsewhere, copy, count):
    few, _, _ = right(states, elsewhere, copy, count)
    for needed in range(1, states.shape[1] + 1):
        same = right(states, elsewhere, copy, needed)[0]
        if (same - states).norm(dim=1).sum() <= (copy - states).norm(dim=1).sum():
            return few, same, needed
    raise ValueError


def changes_its_input(states, elsewhere, copy, count):
    answer = right(states, elsewhere, copy, count)
    elsewhere -= elsewhere.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "You looked at `states`"),
        (
            first(lambda x, e, _, k: project(x, e.mean(0), widest(e, x.shape[1])[-k:])),
            "narrowest directions",
        ),
        (first(lambda *given: right(*given)[0] - given[1].mean(0)), "Add the average state back"),
        (
            first(
                lambda x, e, _, k: project(
                    x, e.mean(0), torch.linalg.svd(e, full_matrices=False).Vh[:k]
                )
            ),
            "before you look",
        ),
        (
            first(lambda x, e, _, k: x @ widest(e, k).T @ widest(e, k) + e.mean(0)),
            "before you project",
        ),
        (first(lambda *given: right(*given)[1]), "Is yours the one with the dictionary's error"),
        (first(lambda x, e, c, k: right(x, e, c, k + 1)[0]), "The first copy should be"),
        (first(lambda x, e, _, k: project(x, x.mean(0), widest(e, k))), "The first copy should be"),
        (number(-1), "Keep more directions"),
        (number(1), "Fewer directions would do"),
        (compares_lengths, "Compare squared errors"),
        (
            lambda *given: (*right(*given)[:2:1][:1], given[0], right(*given)[2]),
            "doesn't keep that",
        ),
        (lambda *given: right(*given)[:2], "Return three things"),
        (lambda *given: [part.mean(0) for part in right(*given)[:2]] + [3], "shape of `states`"),
        (changes_its_input, "changed `elsewhere`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w17b.check(mistake)


# The experiment


@torch.no_grad()
def test_the_second_copy_has_the_error_of_the_dictionary(model):
    states = dictionaries.states_before_dictionary(course_text.windows(6))[:, 1:]
    words, elsewhere = states[:2].flatten(0, 1), states[2:].flatten(0, 1)
    found = dictionaries.dictionary(768)
    copy = found.decode(found.encode(words))
    few, same, needed = right(words, elsewhere, copy, 20)
    budget, error = ((part - words).square().sum() for part in (copy, same))
    assert 0.97 * budget < error <= budget
    assert torch.linalg.matrix_rank(few - elsewhere.mean(0), rtol=1e-4) == 20
    assert 20 < needed < 768


@torch.no_grad()
def test_own_states_do_the_job(model):
    found = dictionaries.dictionary(768)
    test = w17b.Test(w17.lists_twice(3), found)
    scored = test.score(test.words)
    assert scored["divergence"].abs().max() < 1e-6
    logits = model(test.tokens).logits[:, 1:]
    assert_close(test.right(scored["best"]), w17.right_words(logits, test.tokens).mean(1))


def test_samples_are_long_enough_and_no_lists(model):
    """Every piece fills its window, and no word list of the test hides in GPT-2's own texts."""
    tokens = gpt2_samples.windows()
    tokenizer, _ = core.load()
    assert tokens.shape[1] == 128 and len(tokens) == 42
    assert (tokens[:, 0] == tokenizer.bos_token_id).all()
    assert (tokens[:, 1:] != tokenizer.bos_token_id).all()
    ours = {core.token(f" {word}") for word in w17.WORDS.split()}
    for row in tokens.tolist():
        longest = run = 0
        for one in row:
            run = run + 1 if one in ours else 0
            longest = max(longest, run)
        assert longest <= 4


def test_samples_are_a_small_file():
    path = core.HERE / "gpt2_samples.json"
    assert path.stat().st_size < 200_000


# The guide


def guide() -> str:
    """W17's second exercise."""
    sections = re.split(r"(?m)^## ", README)
    text = next(part for part in sections if part.startswith("W17")).split("### Bonus")[0]
    return text.partition("### Second exercise")[2]


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17b"), guide()
    own, fitted = result["dictionary"], result["PCA"]
    pages, lists, texts = (fitted[name] for name in w17b.EVERY)

    def row(label, found):
        return (
            f"| {label} | {found['numbers'][0]} | {w16.spread(found['damage on the pages'])} | "
            f"{w17.spread(found['right words'])} |"
        )

    def right_words(found):
        return w17.percent(found["right words"]["mean"])

    same = [found[w17b.SAME] for found in (pages, lists, texts)]
    quotes = [
        row("Dictionary", own),
        row("PCA, as many numbers", pages[w17b.MANY]),
        row("PCA, same error, fitted on our pages", same[0]),
        row("… on our pages and other lists", same[1]),
        row("… on GPT-2's own texts", same[2]),
        f"the dictionary needs {own['numbers'][1]} numbers per word",
        f"as {own['numbers'][0]} numbers",
        f"`elsewhere` is `[{pages['states']}, 768]`",
        f"With {same[0]['numbers'][0]}, it's a tie",
        f"in {same[0]['less damage in']} of {result['texts']} texts",
        f"{right_words(own)} of the words right with the dictionary's copy",
        f"{right_words(same[0])} with PCA's",
        f"Now PCA gets {right_words(same[1])} right",
        f"It gets {right_words(same[2])} right, but it needs {same[2]['numbers'][0]} numbers",
        f"{own['numbers'][0]} numbers instead of {same[0]['numbers'][0]} or more",
        f"{len(json.loads(gpt2_samples.FILE.read_text(encoding='utf-8')))} texts that GPT-2 wrote itself",
    ]
    assert not [quote for quote in quotes if quote not in text]
    first = result["answers"][f"PCA, {same[0]['numbers'][1]} numbers, {w17b.PAGES}"]
    assert first.count(r"\n") > len(first) / 2
    assert own["damage on the pages"] == core.saved("W16")["stand-ins"][w16.COPY]["divergence"]


def test_guide_quotes_the_other_layers():
    layers, text = core.saved("W17_layers")["layers"], guide()
    names = "dictionary", w17b.PAGES, w17b.LISTS

    def right_words(layer):
        return [layers[layer][name]["right words"]["mean"] for name in names]

    quotes = [
        f"| {layer} | {' | '.join(map(w17.percent, right_words(layer)))} |"
        for layer in ("2", "5", "8", "11")
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert all(right_words(layer)[2] > right_words(layer)[1] for layer in layers)


def test_the_other_lists_share_no_word_with_the_test():
    ours, others = (set(words.split()) for words in (w17.WORDS, w17b.OTHER_WORDS))
    assert not ours & others and len(others) == 116


def test_the_saved_results_can_be_drawn():
    assert w17b.draw(core.saved("W17b")).axes
    assert w17_layers.draw(core.saved("W17_layers")).axes
