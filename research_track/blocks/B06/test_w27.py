"""Compare W27 with stock GPT-2, exact derivatives, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.func import jvp
from torch.testing import assert_close

from . import gpt2_core as core
from . import push, w27

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w27.BROKEN), namespace)  # noqa: S102
    return namespace["broken_push_forward"]


# The exercise


def small_difference(run, states, vector, size=1e-4):
    ahead, behind = run(states + size * vector), run(states - size * vector)
    return ((ahead - behind) / (2 * size)).sum(1).mean(0) / states.shape[1]


def one_position_at_a_time(run, states, vector):
    total = 0
    for position in range(states.shape[1]):
        nudge = torch.zeros_like(states)
        nudge[:, position] = vector
        total = total + jvp(run, (states,), (nudge,))[1].sum(1).mean(0)
    return total / states.shape[1]


def with_the_documented_width(run, states, vector):
    push = vector.view(1, 1, 768).repeat(*states.shape[:2], 1)
    return jvp(run, (states,), (push,))[1].mean(dim=(0, 1))


CORRECT = [
    w27.push_forward,
    small_difference,
    one_position_at_a_time,
    with_the_documented_width,
]


@pytest.mark.parametrize("answer", CORRECT)
def test_check_accepts_correct_answers(answer):
    w27.check(answer)


def response(run, states, vector):
    return jvp(run, (states,), (vector.expand_as(states),))[1]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "not only the last one"),
        (lambda f, s, v: response(f, s, v).sum(1).mean(0), "divide by the number of positions"),
        (lambda f, s, v: response(f, s, v)[:, -1].mean(0), "response at every position"),
        (lambda f, s, v: response(f, s, v).mean(1).sum(0), "Average over the texts"),
        (lambda f, s, v: (f(s + v) - f(s)).mean(1).mean(0), "full size"),
        (lambda f, s, v: (f(s + v) - f(s - v)).mean(1).mean(0) / 2, "Pushing both ways"),
        (lambda f, s, v: f(s + v).mean(1).mean(0), "change in the output"),
        (lambda f, s, v: response(f, s, v).mean(1), "one vector"),
        (lambda f, s, v: v, "not the summed response"),
        (lambda f, s, v: response(f, s, v).sum(1).mean(0) / 4, "not the summed response"),
        (lambda f, s, v: 1.005 * w27.push_forward(f, s, v), "not the summed response"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w27.check(mistake)


# The experiment


def test_the_remaining_blocks_match_stock_gpt2(model):
    tokens = push.tokens_of(push.TEXTS)
    run, words = push.remaining_blocks(tokens, w27.LAYER)
    alone, _ = push.remaining_blocks(tokens, w27.LAYER, alone=True)
    expected = model(tokens).logits[:, 1:]
    for path in (run, alone):
        assert_close(core.lens(path(words)), expected, atol=5e-3, rtol=1e-4)


def test_a_push_matches_backward_passes_through_gpt2(model):
    """Check the averaged slope, and the version in which no change reaches a later word."""
    tokens = push.tokens_of(push.TEXTS, 6)[:2]
    vector, probe = torch.randn(2, core.WIDTH, generator=torch.Generator().manual_seed(0))
    run, words = push.remaining_blocks(tokens, 9)
    alone, _ = push.remaining_blocks(tokens, 9, alone=True)
    everywhere = same = 0.0
    for target in range(words.shape[1]):
        states = words.clone().requires_grad_()
        (run(states)[:, target] @ probe).sum().backward()
        slope = torch.as_tensor(states.grad) @ vector
        everywhere += float(slope.sum())
        same += float(slope[:, target].sum())
    for path, expected in ((run, everywhere), (alone, same)):
        (pushed,) = push.push_all(w27.push_forward, path, words, vector[None])
        assert float(pushed @ probe) == pytest.approx(expected / 12, rel=1e-3)
    assert everywhere != pytest.approx(same, rel=0.05)


def test_answers_that_cannot_be_batched_give_the_same_push(model):
    run, words = push.remaining_blocks(push.tokens_of(push.TEXTS, 6)[:2], 10)
    vectors = torch.randn(3, core.WIDTH, generator=torch.Generator().manual_seed(0))
    together = push.push_all(w27.push_forward, run, words, vectors)
    apart = push.push_all(one_position_at_a_time, run, words, vectors)
    assert_close(together, apart, atol=1e-3, rtol=1e-3)


def test_the_averaging_texts_name_no_country_or_capital():
    names = {*push.CAPITALS, *push.CAPITALS.values()}
    for text in (*push.TEXTS, *push.OTHER_TEXTS):
        assert not names & set(re.findall(r"\w+", text))


def test_the_sentences_differ_only_after_the_country():
    country, later = w27.PLACES.values()
    assert later == f"{country} the"


# The guide


def guide() -> str:
    """The W27 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W27"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W27")
    text = guide()
    printed = w27.summary(result)
    country, later = result["places"].values()
    plain, simpler = "without subtracting the average", "one word first, then its neighbours"
    averaging = list(result["one word later, other averaging"].values())
    alone = later["only the capitals compete"]
    words = result["words"]["one word later"]

    def rate(row):
        return w27.percent(row)

    def interval(row):
        low, high = (f"{end:.0f}" for end in row["interval"])
        return f"[{low}, {high}]"

    gap = w27.points(country["J-lens minus word embedding"]).replace("+0", "0")
    gap = gap.replace("-", "\N{MINUS SIGN}")
    hungary, france = words["Hungary"], words["France"]
    quotes = [
        ", ".join(hungary["logit lens"]["best words"]),
        f"*Budapest* is in place {hungary['logit lens']['place of the capital']:,}",
        f"average of that state over {result['countries']} countries",
        f"your lens gets {rate(country['readers']['J-lens'])}",
        f"the word embedding gets {rate(country['readers']['word embedding'])}",
        f"gap is {gap}",
        f"instead of the state: {rate(later[simpler][w27.ANY_WORD]['capital'])}",
        f"to pick from, it gets {rate(later[simpler][w27.A_COUNTRY]['capital'])}",
        f"it's {rate(alone[w27.ANY_WORD])} without the list and {rate(alone[w27.A_COUNTRY])} with it",
        f"against your lens's {rate(alone['J-lens'])}",
        f"embedding falls to {rate(later['readers']['word embedding'])}",
        f"The logit lens gets {rate(later['readers']['logit lens'])}",
        f"{rate(later['readers']['J-lens'])} {interval(later['readers']['J-lens'])}",
        ", ".join(hungary["J-lens"]["best words"]),
        f"*Paris* is in place {france['J-lens']['place of the capital']}",
        f"{rate(country['readers']['same position'])} at the country",
        f"{rate(later['readers']['same position'])} one word later",
        f"finds the capital for {rate(later[plain]['J-lens'])} of them",
        f"median place {later[plain]['J-lens']['median place']:,}",
        f"give {rate(averaging[0])}",
        f"falls to {rate(averaging[1])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    before_the_mistake = text.split("**Break it.**")[0]
    numbers = set(re.findall(r"\d+(?=%| points)", before_the_mistake))
    assert not [number for number in numbers if number not in printed]
    low, high = later[f"J-lens minus {w27.ANY_WORD}"]["interval"]
    assert low < 0 < high, "The simpler reader does as well."
    for at in (country, later):
        assert at["another country's capital, J-lens"]["percent"] == 0


def test_the_fair_comparison_gives_every_reader_the_same_names(model):
    scores = torch.zeros(3, 10)
    scores[0, 4], scores[1, 5], scores[2, 4] = 1, 1, 1
    scores[:, 9] = 5  # a better word that isn't one of the names
    row = w27.first_choice(scores, torch.tensor([4, 5, 6]))
    assert row["percent"] == pytest.approx(200 / 3)
    country = torch.tensor([core.token(" Hungary"), core.token(" France")])
    vectors = torch.randn(2, core.WIDTH, generator=torch.Generator().manual_seed(0))
    left = w27.without_the_name(vectors, country)
    raised = (left * model.lm_head.weight[country]).sum(-1)
    assert raised.abs().max() < 1e-4


def test_the_simpler_reader_competes_with_all_words_unless_we_help_it(model):
    names = torch.tensor([core.token(" Hungary"), core.token(" France")])
    best = torch.tensor([core.token(" Budapest"), core.token(" France")])
    scores = torch.zeros(2, len(model.lm_head.weight))
    scores[torch.arange(2), best] = 2
    scores[0, names[0]] = 1
    for choices, expected in ((None, best), (names, names)):
        taken, read = w27.one_word_first(scores, choices)
        assert torch.equal(taken, expected)
        assert_close(read, core.lens(model.transformer.wte.weight[expected]))


def test_the_mistake_does_what_the_guide_says(model):
    capital = torch.tensor([core.token(f" {word}") for word in push.CAPITALS.values()])
    run, words = push.remaining_blocks(push.tokens_of(push.TEXTS), w27.LAYER)
    found = []
    for sentence in w27.PLACES.values():
        states = push.country_states(sentence)[w27.LAYER]
        pushed = push.push_all(broken(), run, words, states - states.mean(0))
        found.append(w27.percent(w27.top_ten(push.places(core.lens(pushed), capital))))
    assert f"{found[0]} at the country and {found[1]} one word later" in guide()


def test_the_figure_draws():
    assert w27.draw(core.saved("W27")).axes
