"""Compare W17 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import torch.nn.functional as F
from torch.testing import assert_close

from . import course_text, w17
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
    exec(dedent(w17.BROKEN), namespace)  # noqa: S102
    return namespace["broken_yardsticks"]


# The exercise


def with_library_functions(states, copy, logits, copy_logits):
    """The same two numbers in double precision, returned as a list."""
    spread = states.double().var(0, correction=0).sum()
    explained = 1 - (states - copy).double().square().sum(1).mean() / spread
    own, new = (part.double().log_softmax(-1) for part in (logits, copy_logits))
    return [explained.item(), F.kl_div(new, own, log_target=True, reduction="none").sum(-1)]


def with_cross_entropies(states, copy, logits, copy_logits):
    probabilities = logits.softmax(-1)
    entropy = F.cross_entropy(logits, probabilities, reduction="none")
    crossed = F.cross_entropy(copy_logits, probabilities, reduction="none")
    centered = states - states.mean(0, keepdim=True)
    return 1 - ((states - copy) ** 2).mean() / (centered**2).mean(), crossed - entropy


@pytest.mark.parametrize("answer", [w17.yardsticks, with_library_functions, with_cross_entropies])
def test_correct_answers_pass_the_check_and_run_in_the_experiment(answer):
    w17.check(answer)
    generator = torch.Generator().manual_seed(0)
    sizes = (3, 6, 8), (3, 5, 8), (3, 5, 11), (3, 5, 11)
    states, noise, own, new = (torch.randn(size, generator=generator) for size in sizes)
    given = states, states[:, 1:] + 0.3 * noise, own, new
    ours, theirs = (core.readable(w17.score(each, *given)) for each in (w17.yardsticks, answer))
    assert theirs["explained"] == pytest.approx(ours["explained"], abs=2e-3)
    assert theirs["divergence"]["mean"] == pytest.approx(ours["divergence"]["mean"], abs=2e-3)


def right(*given):
    return w17.yardsticks(*given)


def explained_by(rule):
    """The right divergence, next to another rule for the share of variance."""
    return lambda states, copy, *logits: (rule(states, copy), right(states, copy, *logits)[1])


def divergence_by(rule):
    """The right share of variance, next to another rule for the divergence."""
    return lambda states, copy, own, new: (right(states, copy, own, new)[0], rule(own, new))


def squares(part):
    return part.square().sum()


def kl(own, new):
    own, new = own.log_softmax(-1), new.log_softmax(-1)
    return own.exp() * (own - new)


def changes_its_input(states, copy, logits, copy_logits):
    answer = right(states, copy, logits, copy_logits)
    states -= states.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "raw squared length"),
        (
            explained_by(lambda x, y: 1 - squares(x - y) / squares(x - x.mean(1, keepdim=True))),
            "Average over the words",
        ),
        (
            explained_by(lambda x, y: 1 - squares(x - y) / squares(x - x.mean())),
            "one average per coordinate",
        ),
        (explained_by(lambda x, y: squares(x - y) / squares(x - x.mean(0))), "Subtract it from 1"),
        (
            explained_by(
                lambda x, y: 1 - squares(x - y - (x - y).mean(0)) / squares(x - x.mean(0))
            ),
            "Count the whole error",
        ),
        (
            explained_by(lambda x, y: 1 - (x - y).var(0).sum() / x.var(0).sum()),
            "Count the whole error",
        ),
        (
            explained_by(lambda x, y: 1 - (x - y).square().sum(0) / squares(x - x.mean(0))),
            "is one number",
        ),
        (
            explained_by(
                lambda x, y: 1 - ((x - y).square().sum(0) / (x - x.mean(0)).square().sum(0)).mean()
            ),
            "all coordinates before you divide",
        ),
        (
            explained_by(
                lambda x, y: 1 - ((x - y).square().sum(1) / (x - x.mean(0)).square().sum(1)).mean()
            ),
            "all words before you divide",
        ),
        (
            explained_by(lambda x, y: 1 - (x - y).norm() / (x - x.mean(0)).norm()),
            "not lengths by lengths",
        ),
        (
            explained_by(lambda x, y: 1 - (x - y).square().mean() / x.var()),
            "one average per coordinate|1 minus the squared error",
        ),
        (
            explained_by(lambda x, y: 1 - (x - y).square().sum(-1).mean() / x.var(0).sum()),
            "number of words minus 1",
        ),
        (
            explained_by(lambda x, y: 1 - squares(x - y) / squares(y - y.mean(0))),
            "1 minus the squared error",
        ),
        (
            explained_by(lambda x, y: (1 - squares(x - y) / squares(x - x.mean(0))).clamp(0, 1)),
            "Don't clip it",
        ),
        (divergence_by(lambda own, new: kl(new, own).sum(-1)), "GPT-2's own probabilities"),
        (divergence_by(lambda own, new: -kl(own, new).sum(-1)), "can't be negative"),
        (divergence_by(lambda own, new: kl(own, new).mean(-1)), "instead of averaging"),
        (divergence_by(lambda own, new: kl(own, new).sum(-1).mean()), "one KL divergence per word"),
        (divergence_by(lambda own, new: kl(own, new).sum(0)), "one KL divergence per word"),
        (
            divergence_by(lambda own, new: (own.softmax(-1) * (own - new)).sum(-1)),
            "log-softmax",
        ),
        (divergence_by(lambda own, new: kl(own, new).sum(-1) / 0.6931472), "natural logarithm"),
        (divergence_by(lambda own, new: kl(own, new).abs().sum(-1)), r"sum of p \*"),
        (lambda *given: right(*given)[::-1], "is one number"),
        (lambda *given: right(*given)[0], "two things"),
        (changes_its_input, "changed `states`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w17.check(mistake)


# The experiment


def stock_logits(model, tokens, copy=None):
    """Stock GPT-2, with other states before its ninth block if we pass them."""

    def swap(_, inputs):
        states = inputs[0].clone()
        states[:, 1:] = copy
        return (states, *inputs[1:])

    hook = None if copy is None else model.transformer.h[8].register_forward_pre_hook(swap)
    try:
        return model(tokens).logits[:, 1:]
    finally:
        if hook:
            hook.remove()


@torch.no_grad()
@pytest.mark.parametrize("name", [None, w17.MOVED, w17.RANDOM, "768"])
def test_copies_match_stock_gpt2(model, name):
    """Without a copy we give GPT-2 its own states back, and nothing may change."""
    tokens = course_text.windows(2)
    states = dictionaries.states_before_dictionary(tokens)
    copy = states[:, 1:] if name is None else w17.make_copy(name, states[:, 1:])
    ours = w17.predict(states, copy).log_softmax(-1)
    stock = stock_logits(model, tokens, None if name is None else copy).log_softmax(-1)
    assert_close(ours, stock, atol=2e-3, rtol=1e-4)
    if name is None:
        explained, divergence = w17.yardsticks(states[0, 1:], copy[0], ours[0], stock[0])
        assert explained == 1
        assert divergence.abs().max() < 1e-4


def test_a_list_comes_twice_and_never_repeats_a_word(model):
    tokens = w17.lists_twice(5)
    first, second = tokens[:, 1:25], tokens[:, 25:]
    assert torch.equal(first, second)
    assert all(len(row.unique()) == w17.ITEMS for row in first)


def test_the_job_scores_the_next_word_of_the_second_pass():
    tokens = torch.arange(49).repeat(2, 1)
    logits = F.one_hot(tokens + 1, 60).float()[:, 1:]  # always expects the next number
    assert w17.right_words(logits, tokens).mean(1).tolist() == [1, 1]
    logits[:, : w17.ITEMS] = 0  # what it says in the first pass doesn't count
    logits[1, w17.ITEMS] = F.one_hot(torch.tensor(5), 60).float()
    assert_close(w17.right_words(logits, tokens).mean(1), torch.tensor([1, 22 / 23]))
    assert (w17.job(logits, tokens)["right"], w17.job(logits, tokens)["of"]) == (45, 46)


@torch.no_grad()
def test_the_moved_copy_misses_by_the_same_distance_at_every_word(model):
    states = dictionaries.states_before_dictionary(w17.lists_twice(2))[:, 1:]
    names = w17.MOVED, w17.RANDOM, w17.MATCHED, str(w17.RIVAL)
    moved, pushed, matched, copy = (w17.make_copy(name, states) for name in names)
    assert (moved != states).any(0).any(0).nonzero().flatten().tolist() == [w17.AXIS]
    for other in (moved, pushed, matched):
        distances = ((part - states).norm(dim=-1) for part in (other, copy))
        assert_close(*distances, atol=1e-3, rtol=1e-5)
    center = dictionaries.dictionary(w17.RIVAL).center
    lengths = ((part - center).norm(dim=-1) for part in (matched, copy))
    assert_close(*lengths, atol=1e-3, rtol=1e-5)


# The guide


def guide() -> str:
    """The first exercise of W17, without the second one and the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W17"))


def percent(share):
    return w17.percent(share)


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W17"), guide()
    copies, clean = result["copies"], result["job without a copy"]
    small, third, rival, large = (copies[name] for name in ("768", "3072", "6144", "24576"))
    moved = copies[w17.MOVED]

    def row(name, label):
        lists, job = copies[name]["lists"], copies[name]["job"]
        return (
            f"| {label} | {lists['distance']:.0f} | {percent(lists['explained'])} | "
            f"{lists['divergence']['mean']:.3f} | {w17.spread(job)} |"
        )

    def change(one, other, kind, key):
        return f"from {percent(one[kind][key])} to {percent(other[kind][key])}"

    quotes = [
        f"right {percent(clean['mean'])} of the time",
        f"for all words of {result['lists']} lists",
        f"for {result['texts']} pieces of the course pages",
        row("6144", "Dictionary, 6,144 features"),
        row(w17.RANDOM, "Moved in a random direction"),
        row(w17.MATCHED, "Random, same length as the copy"),
        row(w17.MOVED, "Only coordinate 447 moved"),
        f"{rival['job']['right']} of {clean['of']} words right with one copy",
        f"and {moved['job']['right']} with the other",
        f"explained variance goes {change(third, rival, 'lists', 'explained')}",
        f"the right words go {change(third, rival, 'job', 'mean')}",
        f"the six dictionaries explain {change(small, large, 'lists', 'explained')}",
        f"the same six explain {change(small, large, 'pages', 'explained')}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    for kind in ("pages", "lists"):  # the two copies tie before we round, too
        assert rival[kind]["explained"] == moved[kind]["explained"]


def test_guide_quotes_the_two_largest_dictionaries():
    found, text = core.saved("W17_layers")["two dictionaries"], guide()
    gap = found["larger minus smaller"]
    (low, high), (least, most) = (gap[key]["interval"] for key in ("right words", "divergence"))
    quotes = [
        f"| {found['lists']} lists | Right words | KL divergence |",
        *(
            f"| {int(name):,} features | {100 * row['right words']['mean']:.1f}% | "
            f"{row['divergence']['mean']:.3f} |"
            for name, row in found["widths"].items()
        ),
        (
            f"| Difference | +{100 * gap['right words']['mean']:.1f} [{100 * low:.1f}, "
            f"{100 * high:.1f}] | +{gap['divergence']['mean']:.3f} [{least:.3f}, {most:.3f}] |"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_guide_example_matches_the_saved_result():
    shown, text = core.saved("W17")["example"], guide()
    assert f"*{' '.join(shown['list'][: w17.SHOWN + 1])}" in text
    rows = {
        "Should be": shown["list"][1 : w17.SHOWN + 1],
        "GPT-2": shown["answers"]["GPT-2"],
        "Copy A": shown["answers"][w17.MOVED],
        "Copy B": shown["answers"]["6144"],
    }
    for name, words in rows.items():
        assert f"| {name} | {' | '.join(words)} |" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = w17.experiment(yardsticks=broken(), texts=2, lists=12, widths=(768, 6144, 24576))
    copies, text = result["copies"], guide()
    shares = {name: percent(row["lists"]["explained"]) for name, row in copies.items()}
    assert f"it now explains {shares[w17.AVERAGE]}" in text
    assert f"from {shares['768']} to {shares['24576']}" in text
    assert shares["6144"] == shares[w17.MOVED]
    assert f"still tie, now at {shares[w17.MOVED]}" in text
    assert w17.draw(core.readable(result)).axes
