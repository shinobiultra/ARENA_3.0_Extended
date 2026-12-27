"""Test W17's second exercise with wrong answers, its copies, and every number in the guide."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import course_text, w16, w17, w17_layers, w17b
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


def test_the_number_of_directions_at_both_ends():
    """None if the average state is good enough, and never more than there are."""
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):
        states = torch.randn(200, 4, generator=generator) + 3
        elsewhere = torch.randn(300, 4, generator=generator) + 3
        center = elsewhere.mean(0)
        few, same, needed = right(states, elsewhere, states.clone(), 2)
        assert needed == 4 and few.shape == states.shape
        assert_close(same, states, atol=1e-4, rtol=1e-4)
        _, same, needed = right(states, elsewhere, center.expand_as(states), 2)
        assert needed == 0
        assert_close(same, center.expand_as(states))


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


def with_budget(factor):
    """Stops when the error is a little below, or a little above, the dictionary's."""

    def answer(states, elsewhere, copy, count):
        few, _, _ = right(states, elsewhere, copy, count)
        return few, *right(states, elsewhere, states + factor**0.5 * (copy - states), count)[1:]

    return answer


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
        (with_budget(1.02), "Keep more directions"),
        (with_budget(0.98), "Fewer directions would do"),
        (lambda *given: (*right(*given)[:2], right(*given)[2] + 0.5), "is a whole number"),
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


# The guide


def guide() -> str:
    """W17's second exercise."""
    sections = re.split(r"(?m)^## ", README)
    text = next(part for part in sections if part.startswith("W17")).split("### Bonus")[0]
    return text.partition("### Second exercise")[2]


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17b"), guide()
    own, alone, more = result["dictionary"], *(result["PCA"][name] for name in w17b.EVERY)

    def row(label, found):
        return (
            f"| {label} | {found['numbers'][1]} | {explained(found)} | "
            f"{w17.spread(found['right words'])} |"
        )

    def explained(found):
        return f"{found['explained on the lists']:.1%}".replace("-", "−")

    def right_words(found):
        return w17.percent(found["right words"]["mean"])

    same, paid, fixed = alone[w17b.SAME], alone[w17b.PAID], more[w17b.FIXED]
    picked = result[w17b.PER_WORD][w17b.PAGES]
    total = result["lists"] * (w17.ITEMS - 1)

    def correct(found):
        # With 736 guesses, the saved three decimals identify a unique integer count.
        rate = found["right words"]["mean"]
        (hits,) = [n for n in range(total + 1) if round(n / total, 3) == rate]
        return hits

    fixed_hits, picked_hits = correct(paid), correct(picked)
    extra = same["more damage than the dictionary"]
    low, high = extra["interval"]
    quotes = [
        row("Dictionary", own),
        row("as many numbers", alone[w17b.MANY]),
        row("same error on the pages", same),
        row("same error on the lists", paid),
        row("pick directions for each word", picked),
        row("as many as from our pages alone", fixed),
        row("same error on the pages", more[w17b.SAME]),
        f"needs {own['numbers'][1]} numbers per word instead of {own['numbers'][0]}",
        f"as {own['numbers'][0]} numbers",
        f"`elsewhere` is `[{alone['states']}, 768]`",
        f"With {same['numbers'][0]} numbers, PCA matches the dictionary's error on the pages",
        f"gets {right_words(own)} of the words right with the dictionary's copy",
        f"{right_words(same)} with PCA's",
        (
            f"PCA explains only {same['explained on the lists']:.0%}, and the dictionary "
            f"{own['explained on the lists']:.0%}"
        ),
        f"With {paid['numbers'][1]} numbers, GPT-2 gets {right_words(paid)} right",
        f"Now the same {fixed['numbers'][1]} numbers get {right_words(fixed)} right",
        f"{own['numbers'][0]} numbers instead of {same['numbers'][0]}",
        f"{extra['mean']:+.2f} [{low:+.2f}, {high:+.2f}]".replace("-", "−"),
        f"takes {picked['numbers'][0]} numbers plus direction indices",
        (
            f"With {picked['numbers'][1]} numbers plus direction indices, GPT-2 gets "
            f"{picked_hits} of {total} words right ({right_words(picked)})"
        ),
        (
            f"That's {picked_hits - fixed_hits} more than with the same {paid['numbers'][1]} "
            f"directions for every word ({fixed_hits} right)"
        ),
        (
            f"We chose both {paid['numbers'][1]} and {picked['numbers'][1]} by measuring error "
            "on these very lists"
        ),
    ]
    assert abs(picked["explained on the lists"] - paid["explained on the lists"]) < 0.002
    for place, plain in enumerate((same, paid)):
        pca, chosen, features = (row["numbers"][place] for row in (plain, picked, own))
        assert f"picking closes {(pca - chosen) / (pca - features):.0%} of the gap" in text
    assert not [quote for quote in quotes if quote not in text]
    assert fixed["numbers"] == same["numbers"] and low < 0 < high
    assert own["damage on the pages"] == core.saved("W16")["stand-ins"][w16.COPY]["divergence"]


def test_pca_can_pick_its_directions_for_each_word():
    """Each state lies along one of six directions. One set for all words needs all six of them, and
    a set for each word needs one."""
    generator = torch.Generator().manual_seed(0)
    axis = torch.linalg.qr(torch.randn(40, 40, generator=generator)).Q
    which = torch.arange(3000) % 6
    sign = torch.randn(3000, generator=generator).sign()
    words = (sign * (2 + 0.3 * which))[:, None] * axis[which]
    states, elsewhere = words[:600], words[600:]
    copy = states + 0.5 * axis[which[:600] + 10]
    new, count = w17b.chosen_per_word(states, elsewhere, copy)
    assert count == 1 and w17b.rival(states, elsewhere, copy, 1)[2] == 6
    assert (new - states).square().sum() <= (states - copy).square().sum()
    assert_close(new, states, atol=0.3, rtol=0)


def test_the_other_lists_share_no_word_with_the_test():
    ours, others = (set(words.split()) for words in (w17.WORDS, w17b.OTHER_WORDS))
    assert not ours & others and len(others) == 116


def test_guide_quotes_the_other_layers():
    layers, text = core.saved("W17_layers")["layers"], guide()

    def right_words(layer):
        row = layers[str(layer)]
        return row["dictionary"]["right words"], row[w17b.PAGES][w17_layers.PAID]

    middle = [right_words(layer) for layer in range(3, 8)]
    most = w17.percent(max(own["mean"] for own, _ in middle))
    least = w17.percent(min(rival["mean"] for _, rival in middle))
    own, rival = right_words(11)
    quotes = [
        f"it gets at least {least} right, and the dictionary at most {most}",
        f"{w17.percent(rival['mean'])} against {w17.percent(own['mean'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert rival["interval"][1] < own["interval"][0]
    assert all(rival["interval"][0] > own["interval"][1] for own, rival in middle)


def test_the_saved_results_can_be_drawn():
    assert w17b.draw(core.saved("W17b")).axes
    assert w17_layers.draw(core.saved("W17_layers")).axes
