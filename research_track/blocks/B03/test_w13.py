"""Compare W13 with stock GPT-2, wrong answers and its saved result."""

import random
import re
from collections.abc import Callable
from inspect import getsource
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w13

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w13.BROKEN), namespace)  # noqa: S102
    return namespace["broken_outside_scores"]


# The exercise


def one_group_at_a_time(states, labels, groups, fit):
    """This is honest, too, but it takes thousands of fits on the real rows."""
    scores = torch.zeros(labels.shape)
    for name in groups.unique():
        predict = fit(states[groups != name], labels[groups != name])
        scores[groups == name] = predict(states)[groups == name].float()
    return scores


def with_a_dictionary(states, labels, groups, fit):
    names = sorted(set(groups.tolist()))
    random.Random(3).shuffle(names)
    fold_of = {name: place % 10 for place, name in enumerate(names)}
    fold = torch.tensor([fold_of[name] for name in groups.tolist()])
    order, scores = [], []
    for index in range(10):
        order.append((fold == index).nonzero()[:, 0])
        if len(order[-1]):
            scores.append(fit(states[fold != index], labels[fold != index])(states[order[-1]]))
    return torch.cat(scores)[torch.cat(order).argsort()]


def with_uneven_folds(seed=5):
    """Throwing a ten-sided die for every group is a random deal, too."""

    def thrown(states, labels, groups):
        names, member = groups.unique(return_inverse=True)
        generator = torch.Generator().manual_seed(seed)
        return torch.randint(10, (len(names),), generator=generator)[member]

    return lambda *args: by_fold(thrown)(*args)


@pytest.mark.parametrize("answer", [w13.outside_scores, with_a_dictionary, with_uneven_folds()])
def test_check_accepts_correct_answers(answer):
    w13.check(answer)


def test_check_accepts_every_throw_of_the_die():
    """In a small case, a valid deal can leave folds empty or put most groups in one."""
    # These extra seeds leave one of the ten folds empty on the old 100-group fixture.
    for seed in (*range(200), 752, 1563, 2615, 8319, 9595):
        w13.check(with_uneven_folds(seed))


def by_fold(choose, swap=False):
    """An answer that puts each row in the fold `choose` names."""

    def answer(states, labels, groups, fit):
        fold, scores = choose(states, labels, groups), torch.zeros_like(labels)
        for index in fold.unique():
            rows = fold == index
            if swap:
                scores[~rows] = fit(states[rows], labels[rows])(states[~rows])
            else:
                scores[rows] = fit(states[~rows], labels[~rows])(states[rows])
        return scores

    return answer


def dealt(states, labels, groups, folds=10):
    names, member = groups.unique(return_inverse=True)
    generator = torch.Generator().manual_seed(2)
    return torch.randperm(len(names), generator=generator)[member] % folds


def everything(states, labels, groups, fit):
    return fit(states, labels)(states)


def last_probe_scores_all(states, labels, groups, fit):
    fold = dealt(states, labels, groups)
    for index in fold.unique():
        scores = fit(states[fold != index], labels[fold != index])(states)
    return scores


def forgets_the_order(states, labels, groups, fit):
    fold = dealt(states, labels, groups)
    held = [fit(states[fold != i], labels[fold != i])(states[fold == i]) for i in fold.unique()]
    return torch.cat(held)


def ids_as_positions(states, labels, groups):
    return torch.randperm(len(groups.unique()))[groups] % 10


def shuffled_labels(states, labels, groups, fit):
    return w13.outside_scores(states, labels.flip(0), groups, fit)


def forgets_a_row(states, labels, groups, fit):
    return w13.outside_scores(states, labels, groups, lambda s, y: fit(s[1:], y[1:]))


def trains_twice_on_a_row(states, labels, groups, fit):
    def fit_more(s, y):
        return fit(torch.cat([s, s[:1]]), torch.cat([y, y[:1]]))

    return w13.outside_scores(states, labels, groups, fit_more)


def one_column_for_all(states, labels, groups, fit):
    return w13.outside_scores(states, labels, groups, fit)[:, :1].expand_as(labels)


def honest_in_one_column(states, labels, groups, fit):
    scores = w13.outside_scores(states, labels, groups, fit)
    scores[:, 1:] = fit(states, labels)(states)[:, 1:]
    return scores


def changes_its_input(states, labels, groups, fit):
    scores = w13.outside_scores(states, labels, groups, fit)
    states -= states.mean(0)
    return scores


def chunks_of_sorted_ids(states, labels, groups):
    names, member = groups.unique(return_inverse=True)
    return member * 10 // len(names)


def every_tenth(listed):
    """No shuffle: every tenth group of this list goes to the same fold."""

    def choose(states, labels, groups):
        place = {name: index for index, name in enumerate(listed(groups.tolist()))}
        return torch.tensor([place[name] % 10 for name in groups.tolist()])

    return by_fold(choose)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "whole groups"),
        (by_fold(lambda s, y, g: torch.arange(len(s)) * 10 // len(s)), "whole groups"),
        (everything, "that very row"),
        (last_probe_scores_all, "that very row"),
        (by_fold(lambda s, y, g: y[:, 0]), "one kind of label"),
        (by_fold(dealt, swap=True), "not on the fold"),
        (by_fold(lambda s, y, g: g % 10), "one fold"),
        (by_fold(ids_as_positions), "names"),
        (forgets_the_order, "back in order"),
        (shuffled_labels, "same rows"),
        (by_fold(lambda *args: dealt(*args, folds=3)), "ten folds"),
        (one_group_at_a_time, "ten folds"),
        (forgets_a_row, "every row outside"),
        (trains_twice_on_a_row, "every row outside"),
        (one_column_for_all, "columns of the scores"),
        (honest_in_one_column, "from one probe"),
        (lambda *args: w13.outside_scores(*args)[:, 0], "one row of scores"),
        (lambda *args: w13.outside_scores(*args).round(), "Don't round"),
        (lambda *args: w13.outside_scores(*args).abs(), "change their sign"),
        (by_fold(chunks_of_sorted_ids), "Shuffle the groups"),
        (by_fold(lambda s, y, g: g.unique(return_inverse=True)[1] % 10), "Shuffle the groups"),
        (every_tenth(dict.fromkeys), "order of the ids or of the rows"),
        (every_tenth(set), "Shuffle the groups"),
        (changes_its_input, "changed `states`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w13.check(mistake)


def test_the_worked_answer_runs_in_a_notebook():
    """The notebooks copy the function into a cell that knows only `torch` and these two names."""
    namespace: dict = {"torch": torch, "Tensor": torch.Tensor, "Callable": Callable}
    exec(getsource(w13.outside_scores), namespace)  # noqa: S102
    w13.check(namespace["outside_scores"])


# The probe and the words


def test_fit_leaves_each_row_out_in_turn(monkeypatch):
    """The penalty `fit` picks must match a slow search that refits without each row."""
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(40, 6, dtype=torch.float64, generator=generator)
    noise = torch.randn(40, 3, dtype=torch.float64, generator=generator)
    labels = (states[:, :3] + 1.5 * noise).sign()

    def slow(rows, aims, penalty):
        centered = rows - rows.mean(0)
        # `fit` sets the strength of the penalty once, from all of its training rows.
        strength = penalty * (states - states.mean(0)).square().sum() / len(states)
        gram = centered.T @ centered + strength * torch.eye(6, dtype=torch.float64)
        weights = torch.linalg.solve(gram, centered.T @ (aims - aims.mean(0)))
        return lambda new: (new - rows.mean(0)) @ weights + aims.mean(0)

    right = []
    for penalty in w13.PENALTIES:
        others = [torch.arange(40) != row for row in range(40)]
        left_out = [slow(states[k], labels[k], penalty)(states[~k]) for k in others]
        right.append(((torch.cat(left_out) > 0) == (labels > 0)).double().mean(0))
    best = torch.stack(right).argmax(0).tolist()
    scores = w13.fit(states, labels)(states)
    for column, choice in enumerate(best):
        expected = slow(states, labels, w13.PENALTIES[choice])(states)[:, column]
        assert_close(scores[:, column], expected)


def test_the_coins_know_nothing_about_the_folds():
    """No column may agree with the parity of a deal, whichever small seed the learner takes."""
    flips = w13.coins(198)
    for seed in range(100):
        fold = torch.randperm(198, generator=torch.Generator().manual_seed(seed)) % 10
        same = ((fold % 2 * 2 - 1)[:, None] == flips).double().mean(0)
        assert (same - 0.5).abs().max() < 0.2


def test_every_round_of_coins_is_fair():
    flips = w13.coins(198)
    assert flips.shape == (198, w13.DRAWS)
    assert not flips.sum(0).any()
    assert len(flips.unique(dim=1).T) == w13.DRAWS


def test_no_noun_is_listed_twice():
    for pairs in (w13.LIVING + w13.THINGS, w13.SYNONYMS):
        forms = [form for pair in pairs for form in pair]
        assert len(set(forms)) == len(forms)


# The experiment


@torch.no_grad()
def test_states_match_stock_gpt2(model, monkeypatch):
    monkeypatch.setattr(w13, "SENTENCES", (w13.SENTENCES[0], w13.SENTENCES[2]))
    words = ("dogs", "camera")
    tokens = torch.tensor([core.token(f" {word}") for word in words])
    ours = w13.last_states(model.transformer, tokens)
    for column, sentence in enumerate(w13.SENTENCES):
        text = core.encode([f"{sentence} {word}" for word in words])
        stock = model(text, output_hidden_states=True).hidden_states[w13.AFTER][:, -1]
        assert_close(ours[:, column], stock.double(), atol=2e-3, rtol=1e-4)


def test_the_untrained_network_has_its_own_weights(model):
    fresh = w13.untrained()
    table, trained = fresh.wte.weight, model.transformer.wte.weight
    assert table.shape == trained.shape
    assert not torch.allclose(table, trained, atol=1e-2)
    assert torch.equal(table, w13.untrained().wte.weight)


def test_a_split_word_is_refused(model):
    with pytest.raises(ValueError, match="several tokens"):
        w13.tokens_of([("dog", "archaeopteryx")])


# The guide


def guide() -> str:
    """The W13 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W13"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W13")
    text, printed = guide(), w13.summary(result)
    gpt2, fresh = (result["exams"][name] for name in (w13.TRAINED, w13.UNTRAINED))
    pairs = result["synonyms"]
    coins = core.saved("W13_models")["coins"]

    def coin(splits, split):
        return w13.percent(splits[split]["coin"])

    def ranged(row):
        return f"{w13.percent(row)} [{w13.spread(row['interval'])}]".replace("-", "–")

    def called(trained_on):
        return f"{100 * result['new kinds'][trained_on]['called living']:.0f}%"

    def with_interval(splits, split):
        row = splits[split]["coin"]
        return ranged(row)

    def in_every_model(split, plain=True):
        rows = [one["exams"][split]["coin"] for one in coins.values()]
        cells = [w13.percent(row) if plain else ranged(row) for row in rows]
        return " | " + " | ".join(cells) + " |"

    quotes = [
        f"each of {result['nouns']} nouns",
        f"{result['nouns'] * 2 * result['sentences']:,} in all",
        f"Here it's {with_interval(gpt2, 'token')}, for tokens it has never seen",
        "in the nine other sentences" + in_every_model("sentence"),
        "never *dogs*" + in_every_model("token", plain=False),
        "neither *dogs* nor *dog*" + in_every_model("noun"),
        "({}, {} and {} nouns".format(*(one["nouns"] for one in coins.values())),
        "still gets 99% on new nouns, in each model",
        f"the word embeddings alone get {coin(result['exams'][w13.EMBEDDING], 'token')}",
        f"each of {result['synonym pairs']} pairs",
        f"equally many nouns and their plurals, it's {w13.percent(result['as few nouns'])}",
        f"names the right coin {ranged(pairs)} of the time",
        f"random weights (gray) gets {coin(fresh, 'token')} on new tokens",
        f"it calls only {called('animals')} of the people living",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert {w13.percent(one["exams"]["noun"]["living"]) for one in coins.values()} == {"99%"}
    for split, row in coins["GPT-2"]["exams"].items():
        assert w13.percent(row["coin"]) == coin(gpt2, split), "W13_models measures the same."
    # The paper in the question isn't ours.
    before_the_mistake = re.sub(r"(?m)^\|.*$|right for 90%", "", text.split("**Break it.**")[0])
    numbers = set(re.findall(r"\d+(?=%)", before_the_mistake))
    assert not [number for number in numbers if f"{number}%" not in printed]
    guesses = gpt2["token"]["guesses"]
    assert (guesses["dog"][0], guesses["knife"][0]) == (1, 0), "The guide names these coins."
    assert "*Dog* gets heads, *knife* gets tails" in text


def test_the_mistake_is_one_exam_with_three_names():
    """It never looks at the groups, so every way of holding out gives the same scores."""
    generator = torch.Generator().manual_seed(0)
    states = torch.randn(60, 8, dtype=torch.float64, generator=generator)
    labels, groups = w13.coins(60, draws=3), torch.arange(60) // 6
    scores = broken()(states, labels, groups, w13.fit)
    assert torch.equal(scores, broken()(states, labels, groups.flip(0) % 4, w13.fit))
    assert not torch.equal(scores, w13.outside_scores(states, labels, groups, w13.fit))


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(model):
    """Its three exams are the same (see above), so one of them on all the real rows is enough."""
    nouns = w13.tokens_of(w13.LIVING + w13.THINGS)
    states = w13.last_states(model.transformer, nouns.flatten()).unflatten(0, (-1, 2))
    exam = w13.exams(broken(), states, nouns, splits=("noun",))["noun"]
    assert f"{w13.percent(exam['coin'])} on all three" in guide()


def test_the_figure_and_table_work_without_the_extras():
    """The wrong version runs without the synonyms and the larger vocabularies."""
    result = core.saved("W13")
    del result["synonyms"], result["new kinds"], result["many words"]
    del result["exams"][w13.EMBEDDING]
    assert w13.draw(result).axes
    assert "new noun" in w13.summary(result)
