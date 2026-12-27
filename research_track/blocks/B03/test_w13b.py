"""Check W13's second exercise against wrong answers, the words and its saved results."""

import inspect
import re
from itertools import count
from textwrap import dedent
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w13, w13_models, w13b
from . import gpt2_core as core
from .nouns import THINGS

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module", params=("GPT-2", "SmolLM2"))
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w13b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_against_shuffled"]


# The exercise


def with_a_dictionary(labels, tokens, nouns, guess, generator):
    label_of = dict(zip(nouns.tolist(), labels.tolist(), strict=True))
    names = list(label_of)
    order = torch.randperm(len(names), generator=generator).tolist()
    dealt = {name: label_of[names[other]] for name, other in zip(names, order, strict=True)}
    shuffled = torch.tensor([dealt[noun] for noun in nouns.tolist()])
    answer = torch.zeros(2, 2, len(labels), dtype=torch.long)
    for column, groups in enumerate((tokens, nouns)):
        for row, one in enumerate((labels, shuffled)):
            answer[row, column] = guess(one, groups) == one
    return answer


@pytest.mark.parametrize("answer", [w13b.against_shuffled, with_a_dictionary])
def test_check_accepts_correct_answers(answer):
    w13b.check(answer)


def shuffled_by(make):
    """A wrong way to make the shuffled labels, and everything else right."""

    def answer(labels, tokens, nouns, guess, generator):
        shuffled = make(labels, tokens, nouns, generator)
        return torch.stack(
            [
                torch.stack([guess(one, groups) == one for groups in (tokens, nouns)])
                for one in (labels, shuffled)
            ]
        )

    return answer


def over_rows(labels, tokens, nouns, generator):
    return labels[torch.randperm(len(labels), generator=generator)]


def new_ones(labels, tokens, nouns, generator):
    names, member = nouns.unique(return_inverse=True)
    return torch.randint(3, (len(names),), generator=generator)[member]


def its_own_seed(labels, tokens, nouns, generator):
    names, member = nouns.unique(return_inverse=True)
    of_noun = torch.empty(len(names), dtype=labels.dtype)
    of_noun[member] = labels
    return of_noun[torch.randperm(len(names), generator=torch.Generator().manual_seed(0))][member]


def scored_against_the_real_ones(labels, tokens, nouns, guess, generator):
    names, member = nouns.unique(return_inverse=True)
    of_noun = torch.empty(len(names), dtype=labels.dtype)
    of_noun[member] = labels
    shuffled = of_noun[torch.randperm(len(names), generator=generator)][member]
    return torch.stack(
        [
            torch.stack([guess(one, groups) == labels for groups in (tokens, nouns)])
            for one in (labels, shuffled)
        ]
    )


def two_shuffles(labels, tokens, nouns, guess, generator):
    return torch.stack(
        [
            w13b.against_shuffled(labels, groups, groups_too, guess, generator)[:, 0]
            for groups, groups_too in ((tokens, nouns), (nouns, nouns))
        ],
        dim=1,
    )


COUNTER = count()


def without_the_generator(labels, tokens, nouns, guess, generator):
    own = torch.Generator().manual_seed(next(COUNTER))
    return w13b.against_shuffled(labels, tokens, nouns, guess, own)


def ten_nouns_only(labels, tokens, nouns, generator):
    names, member = nouns.unique(return_inverse=True)
    of_noun = torch.empty(len(names), dtype=labels.dtype)
    of_noun[member] = labels
    of_noun[:10] = of_noun[:10][torch.randperm(10, generator=generator)]
    return of_noun[member]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), r"\*dog\* and \*dogs\* can have different labels"),
        (shuffled_by(over_rows), "different sentences"),
        (shuffled_by(new_ones), "more common than before"),
        (shuffled_by(its_own_seed), "Draw the shuffle from `generator`"),
        (shuffled_by(lambda labels, *_: labels), "twice about shuffled ones"),
        (without_the_generator, "same seed should give the same shuffle"),
        (shuffled_by(ten_nouns_only), "of the nouns keep their label"),
        (scored_against_the_real_ones, "the labels that this probe was trained on"),
        (two_shuffles, "four times"),
        (lambda *args: w13b.against_shuffled(*args).flip(0), "real labels first"),
        (lambda *args: w13b.against_shuffled(*args).flip(1), "real labels first"),
        (lambda *args: w13b.against_shuffled(*args).double().mean(-1), r"\[2, 2, row\]"),
        (lambda *args: None, r"\[2, 2, row\]"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w13b.check(mistake)


def test_the_broken_run_fits_the_experiment():
    stand_in = SimpleNamespace(experiment=inspect.signature(w13b.experiment).bind)
    call = eval(w13b.BROKEN_RUN, {"w13b": stand_in, "broken_against_shuffled": broken()})
    assert call.arguments["against_shuffled"].__name__ == "broken_against_shuffled"


# The words and the probe


def test_every_thing_has_one_article():
    assert set(w13b.GERMAN) == {english for english, _ in THINGS}
    articles: dict[str, set] = {}
    for article, word in w13b.GERMAN.values():
        articles.setdefault(word, set()).add(article)
    assert all(len(some) == 1 for some in articles.values()), "One word, one article."
    assert w13b.GERMAN["shop"] == w13b.GERMAN["store"] == ("der", "Laden")


def test_the_kept_probe_is_the_probe_of_w13():
    """`Prober` deals the folds and fits as `outside_scores` does, and takes the highest score."""
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(90, 8, dtype=torch.float64, generator=generator)
    groups = 3 * torch.randperm(90, generator=generator) // 9
    prober = w13b.Prober(states)
    for shift in (0, 1):
        labels = ((states[:, 0] > 0).long() + (states[:, 1] > 0.5).long() + shift) % 3
        aims = torch.nn.functional.one_hot(labels).double() * 2 - 1
        wanted = w13.outside_scores(states, aims, groups, w13.fit).argmax(-1)
        assert torch.equal(prober.guess(labels, groups), wanted)
    assert len(prober.kept) == 1, "The slow part should run once for each way to hold out."


def test_the_lookup_needs_the_other_form():
    """It knows a label if the noun's other form is in the training rows, and never otherwise."""
    tokens = torch.arange(200).repeat_interleave(2)
    nouns, labels = tokens // 2, (tokens // 2) % 5 % 3  # label 2 is on a fifth of the nouns
    lookup = w13b.Lookup(nouns)
    fold = w13b.deal(tokens, 0)
    other = fold[(tokens ^ 1) * 2]  # the fold of the noun's other form
    found = lookup.guess(labels, tokens) == labels
    assert found[other != fold].all() and (other != fold).double().mean() > 0.8
    assert len(set(lookup.guess(labels, nouns).tolist())) <= 2, "Only a common label is left."


@torch.no_grad()
def test_states_match_the_stock_model(model):
    words = torch.tensor([model.token(" dog"), model.token(" tables")])
    after = model.at_depth(w13b.DEPTH)
    found = w13b.last_states(model, words, after)
    for row, word in enumerate(words):
        for column in (0, 4):
            start = model.encode([w13.SENTENCES[column]])[0]
            stock = model.model(torch.cat([start, word[None]])[None], output_hidden_states=True)
            expected = stock.hidden_states[after][0, -1].double()
            assert_close(found[row, column], expected, atol=1e-2, rtol=1e-3)


def test_estimate_and_interval_measure_the_same():
    """German words come with one or two English ones. Here a probe is right only about the three
    that have two, and we count rows in both numbers: 6 of 99 English words, not 3 of 96 German."""
    german = torch.cat([torch.arange(96), torch.arange(3)])
    rows = german.repeat_interleave(20)
    found = w13b.rate((rows < 3).repeat(2, 1), 7 * rows + 5)
    assert found["rate"] == pytest.approx(6 / 99)
    generator = torch.Generator().manual_seed(1)
    drawn = torch.randint(96, (20_000, 96), generator=generator)
    twice = (drawn < 3).double().sum(1)  # each brings two English words, and both are right
    wanted = (2 * twice / (96 + twice)).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64))
    assert found["interval"] == pytest.approx(wanted.tolist(), abs=1e-9)
    # A probe that is right about every row has no doubt left, whatever the groups are.
    assert w13b.rate(torch.ones(2, len(rows)), rows)["interval"] == [1, 1]


def test_with_equal_groups_the_interval_is_the_usual_one():
    right = torch.rand(3, 120, generator=torch.Generator().manual_seed(0)) > 0.4
    nouns = torch.arange(120) // 6
    per_noun = right.double().mean(0).view(20, 6).mean(1)
    assert w13b.rate(right, nouns)["interval"] == pytest.approx(core.interval(per_noun), abs=1e-6)


def test_rows_keep_words_and_labels_together(model):
    rows = w13b.Rows(model, THINGS[:4] + [("rhododendron", "rhododendrons")])
    assert len(rows.pairs) == 4, "A word that the model splits is left out."
    assert rows.states.shape == (4 * 2 * len(w13.SENTENCES), model.width)
    table = rows.tokens == model.token(" tables")
    assert table.sum() == len(w13.SENTENCES)
    assert set(rows.nouns[table].tolist()) == {0}
    assert set(w13b.articles_of(rows)[table].tolist()) == {0}, "der Tisch"


# The guide


def guide() -> str:
    """The text of the second exercise."""
    section = re.split(r"(?m)^## (?=W\d\d)", README)[3]
    return section.split("### Second exercise")[1].split("\n### ")[0]


def shown(row):
    low, high = (100 * edge for edge in row["interval"])
    return f"{100 * row['rate']:.0f}% [{low:.0f}–{high:.0f}]"


def test_guide_quotes_the_saved_results():
    live, more = core.saved("W13b"), core.saved("W13_models")
    text, models = guide(), more["articles"]
    gpt2, other = live["GPT-2"], models["Qwen2.5"]
    articles, living = gpt2["article"], gpt2["living"]

    def table(name, kind):
        cells = [shown(models[name]["article"][kind][split]) for split in w13b.SPLITS]
        return f"| {name}, {kind} | " + " | ".join(cells) + " |"

    def looked_up(kind):
        cells = [shown(gpt2["article, looked up"][kind][split]) for split in w13b.SPLITS]
        return f"| No model, looked up, {kind} | " + " | ".join(cells) + " |"

    doors = next(one for one in gpt2["examples"] if one["word"] == "doors")
    assert (doors["new token"], doors["new noun"]) == ("die", "das")
    quotes = [
        f"We label {articles['nouns']} English things",
        f"it's right {w13b.percent(articles['real']['new token']['rate'])} of the time",
        f"the most common article gets {w13b.percent(articles['most common'])}",
        *(table(name, kind) for name in models for kind in ("real", "shuffled")),
        *(looked_up(kind) for kind in ("real", "shuffled")),
        "({}, {} and {} in the three models)".format(
            *(one["article"]["nouns"] for one in models.values())
        ),
        shown(gpt2["new German word"]),
        f"gets {w13b.percent(living['real']['new noun']['rate'])} on new nouns",
        w13b.percent(living["shuffled"]["new noun"]["rate"]),
        w13b.percent(more["shuffled over tokens"]["GPT-2"]["new token"]["rate"]),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert {name: models[name] for name in live} == live, "The longer run repeats these."
    assert other["article"]["real"]["new noun"]["interval"][0] < other["article"]["most common"]
    printed = w13b.summary(live) + w13b.second_summary(live) + w13_models.summary(more)
    numbers = set(re.findall(r"\d+(?=%)", text))
    assert not [number for number in numbers if f"{number}%" not in printed]
    # The first printout stays silent about the question that follows it.
    german = w13b.show(gpt2["new German word"])
    assert german in w13b.second_summary(live)
    assert german not in w13b.summary(live) and "German word" not in w13b.summary(live)


def test_the_longer_run_makes_the_same_mistake():
    """`w13_models.over_tokens` is `BROKEN`, written out."""
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(120, 6, dtype=torch.float64, generator=generator)
    tokens, nouns = torch.arange(120) // 3, torch.arange(120) // 6
    prober, labels = w13b.Prober(states), nouns % 3
    ours, theirs = (
        function(labels, tokens, nouns, prober.guess, torch.Generator().manual_seed(1))
        for function in (w13_models.over_tokens, broken())
    )
    assert torch.equal(ours, theirs)
