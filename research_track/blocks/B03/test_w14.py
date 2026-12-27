"""Compare W14 with stock GPT-2, wrong answers and its saved result."""

import re
from inspect import getsource
from textwrap import dedent
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w14

README = (core.HERE / "README.md").read_text(encoding="utf-8")
LAST, BEFORE, OTHER = w14.SETS


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w14.BROKEN), namespace)  # noqa: S102
    return namespace["broken_read_elsewhere"]


# The exercise


def with_loops(direction, home, home_plural, away, away_plural):
    here, there = (home @ direction).tolist(), (away @ direction).tolist()
    labels = away_plural.tolist()

    def average(scores, chosen):
        kept = [score for score, keep in zip(scores, chosen, strict=True) if keep]
        return sum(kept) / len(kept)

    def accuracy(cutoff):
        verdicts = [(score > cutoff) == label for score, label in zip(there, labels, strict=True)]
        return sum(verdicts) / len(verdicts)

    middle = (average(here, home_plural) + average(here, ~home_plural)) / 2
    pairs = [
        1.0 if a > b else 0.5 if a == b else 0.0
        for a, plural in zip(there, labels, strict=True)
        for b, other in zip(there, labels, strict=True)
        if plural and not other
    ]
    return [accuracy(middle), accuracy(sum(there) / len(there)), sum(pairs) / len(pairs)]


def with_ranks(direction, home, home_plural, away, away_plural):
    frozen, recentred, _ = w14.read_elsewhere(3 * direction, home, home_plural, away, away_plural)
    scores = away @ direction
    gaps = scores[:, None] - scores
    ranks = (gaps > 0).sum(1) + ((gaps == 0).sum(1) + 1) / 2
    count = away_plural.sum()
    above = ranks[away_plural].sum() - count * (count + 1) / 2
    return frozen, recentred, above / (count * (~away_plural).sum())


@pytest.mark.parametrize("answer", [w14.read_elsewhere, with_loops, with_ranks])
def test_check_accepts_correct_answers(answer):
    w14.check(answer)


def wrong(place, value):
    """The right answer with one number replaced."""

    def answer(direction, home, home_plural, away, away_plural):
        answers = list(w14.read_elsewhere(direction, home, home_plural, away, away_plural))
        here, there = home @ direction, away @ direction
        answers[place] = value(here, home_plural, there, away_plural, answers)
        return answers

    return answer


def accuracy(there, plural, cutoff):
    return ((there > cutoff) == plural).double().mean()


def halfway(scores, plural):
    return (scores[plural].mean() + scores[~plural].mean()) / 2


def forgets_ties(direction, home, home_plural, away, away_plural):
    frozen, recentred, _ = w14.read_elsewhere(direction, home, home_plural, away, away_plural)
    there = away @ direction
    return frozen, recentred, (there[away_plural][:, None] > there[~away_plural]).double().mean()


def changes_its_input(direction, home, home_plural, away, away_plural):
    answer = w14.read_elsewhere(direction, home, home_plural, away, away_plural)
    away -= away.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "not the verdicts"),
        (wrong(0, lambda h, hp, t, tp, a: accuracy(t, tp, 0)), "not at zero"),
        (wrong(0, lambda h, hp, t, tp, a: accuracy(t, tp, h.mean())), "isn't the mean of all"),
        (wrong(0, lambda h, hp, t, tp, a: accuracy(t, tp, halfway(t, tp))), "home states"),
        (wrong(1, lambda h, hp, t, tp, a: accuracy(t, tp, halfway(t, tp))), "away's labels"),
        (wrong(1, lambda h, hp, t, tp, a: accuracy(t, tp, h.mean())), "not at home"),
        (wrong(1, lambda h, hp, t, tp, a: accuracy(t, tp, t.median())), "not the median"),
        (wrong(2, lambda h, hp, t, tp, a: 1 - a[2]), "other way round"),
        (forgets_ties, "count as half"),
        (lambda *args: w14.read_elsewhere(*args)[:2], "three numbers"),
        (changes_its_input, "changed one of its inputs"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w14.check(mistake)


def test_the_worked_answer_runs_in_a_notebook():
    """The notebooks copy the function into a cell that knows only `torch` and `Tensor`."""
    namespace: dict = {"torch": torch, "Tensor": torch.Tensor}
    exec(getsource(w14.read_elsewhere), namespace)  # noqa: S102
    w14.check(namespace["read_elsewhere"])


# The experiment


@pytest.fixture(scope="module")
def sentence(model):
    frame, fillers = w14.SETS[BEFORE]
    with torch.no_grad():
        return w14.Sentences(frame, fillers.split()[1], w14.shared_start(frame))


@torch.no_grad()
def test_states_and_verbs_match_stock_gpt2(model, sentence):
    rows = torch.tensor([0, 1, 77, 119])
    texts = [sentence.texts[row] for row in rows]
    assert texts[1] == "The dogs near the red door"
    stock = model(core.encode(texts), output_hidden_states=True)
    for after in w14.AFTER:
        ours = sentence.last[after][rows]
        assert_close(ours, stock.hidden_states[after][:, -1], atol=2e-3, rtol=1e-4)
    logits = stock.logits[:, -1]
    expected = logits[:, core.token(" are")] - logits[:, core.token(" is")]
    assert_close(sentence.verb[rows], expected, atol=1e-3, rtol=1e-4)


@torch.no_grad()
def test_pushes_match_a_hook_on_stock_gpt2(model, sentence):
    after = w14.AFTER[0]
    new = sentence.new.nonzero()[:, 0]
    assert_close(sentence.push(torch.zeros(len(new), core.WIDTH), after), sentence.verb[new])
    change = torch.randn(len(new), core.WIDTH, generator=torch.Generator().manual_seed(0))
    change = 40 * change / change.norm(dim=1, keepdim=True)

    def push(block, args, kwargs):
        resid = args[0].clone()
        resid[:, -1] += change[:3]
        return (resid, *args[1:]), kwargs

    hook = model.transformer.h[after].register_forward_pre_hook(push, with_kwargs=True)
    try:
        logits = model(core.encode([sentence.texts[row] for row in new[:3]])).logits[:, -1]
    finally:
        hook.remove()
    expected = logits[:, core.token(" are")] - logits[:, core.token(" is")]
    pushed = sentence.push(change, after)[:3]
    assert_close(pushed, expected, atol=2e-3, rtol=1e-3)
    assert (pushed - sentence.verb[new[:3]]).abs().min() > 1e-3


@torch.no_grad()
def test_swaps_match_a_hook_on_stock_gpt2(model, monkeypatch):
    monkeypatch.setattr(w14, "NOUNS", w14.NOUNS[:3])
    monkeypatch.setattr(w14, "SWAPS", (4, 10))
    grid = w14.swap_states("The {noun} near the old door")
    assert grid["words"] == ["The", "[noun]", "near", "the", "old", "door"]
    tokens = core.encode([f"The {noun} near the old door" for noun in w14.words()])
    twin = [1, 0, 3, 2, 5, 4]

    def margins(logits):
        return (logits[:, -1, core.token(" are")] - logits[:, -1, core.token(" is")]).double()

    stock = model(tokens, output_hidden_states=True)
    before = margins(stock.logits)
    for after, row in grid["switched"].items():
        singles = [([place], pair) for place, pair in enumerate(zip(row, grid["margin"][after]), 1)]
        both = tuple(grid[f"noun and next word, {name}"][after] for name in ("switched", "margin"))
        for places, (switched, moved) in [*singles, ([2, 3], both)]:
            states = stock.hidden_states[int(after)].clone()
            states[:, places] = states[twin][:, places]
            hook = model.transformer.h[int(after)].register_forward_pre_hook(
                lambda block, args, kwargs, states=states: ((states, *args[1:]), kwargs),
                with_kwargs=True,
            )
            try:
                now = margins(model(tokens).logits)
            finally:
                hook.remove()
            assert switched == pytest.approx(((now > 0) != (before > 0)).double().mean().item())
            singular, plural = slice(0, None, 2), slice(1, None, 2)
            gone = (now[singular] - before[singular]).sum() + (before[plural] - now[plural]).sum()
            whole = 2 * (before[plural] - before[singular]).sum()
            assert moved == pytest.approx((gone / whole).item(), abs=1e-3)
    assert grid["switched"]["10"][-1] > 0.5


def test_the_margin_moves_all_the_way_when_the_sentences_trade_places():
    before = torch.tensor([-3.0, 1.0, -1.0, 2.0])
    assert w14.switched_and_moved(before, before[[1, 0, 3, 2]]) == (1, pytest.approx(1))
    assert w14.switched_and_moved(before, before) == (0, 0)
    assert w14.switched_and_moved(before, torch.tensor([-2.0, 0.5, -0.5, 1.5]))[0] == 0


def test_balanced_and_perfectly_ranked_scores_can_still_miss_at_the_mean():
    scores = torch.tensor([0.0, 0.0, 1.0, 7.0])
    plural = torch.tensor([False, False, True, True])
    states = scores[:, None]
    _, recentred, auc = w14.read_elsewhere(torch.ones(1), states, plural, states, plural)
    assert auc == 1
    assert scores.mean() == 2
    assert recentred == 0.75


def test_an_auc_of_one_half_does_not_rule_out_a_cutoff():
    """One plural is far above and one far below the singulars. A cutoff still gets three right."""
    one, scores = torch.ones(1), torch.tensor([-1.0, 1.0, 0.0, 0.0])
    plural = torch.tensor([True, True, False, False])
    auc = w14.read_elsewhere(one, scores[:, None], plural, scores[:, None], plural)[2]
    cutoff = w14.best_cutoff(scores, plural)
    assert auc == 0.5
    assert 0 < cutoff < 1
    assert accuracy(scores, plural, cutoff) == 0.75


def test_the_same_score_can_still_tell_the_number_when_the_fitted_cutoff_fails():
    """In the W14 counterfactual, distance from zero still separates the two groups."""
    known = torch.tensor([0.0, 0.0, -4.0, 4.0])
    new = torch.tensor([0.0, 0.0, -1.0, 1.0])
    plural = torch.tensor([False, False, True, True])
    cutoff = w14.best_cutoff(known, plural)
    auc = w14.read_elsewhere(torch.ones(1), known[:, None], plural, new[:, None], plural)[2]
    assert cutoff == 2
    assert auc == accuracy(new, plural, cutoff) == 0.5
    assert accuracy(new.abs(), plural, 0.5) == 1


def test_the_best_cutoff_is_chosen_and_scored_on_different_nouns():
    """The words that place the cutoff sit 5 higher than at home, and the new ones 9 higher. So the
    cutoff is right for the first kind only, and calls every new word plural."""
    training, plural = w14.training_words(), torch.tensor([False, True]).repeat(len(w14.NOUNS))
    noise = torch.randn(len(plural), 3, generator=torch.Generator().manual_seed(0))

    def stand_in(moved):
        scores = plural * 2.0 - 1 + moved
        states = torch.cat([scores[:, None], 0.01 * noise], dim=1).double()
        return SimpleNamespace(states=lambda after, chosen: (states[chosen], plural[chosen]))

    home = stand_in(torch.zeros(len(plural)))
    apart = stand_in(torch.where(training, 5.0, 9.0))
    table = w14.with_the_best_cutoff([home, apart], after=6)
    assert table.tolist() == [[1, 0.5], [1, 0.5]]


def test_you_can_try_a_push(model):
    assert w14.push_verbs(0).startswith("0 of 60 verbs switch: 0 from are to is, 0 from is to are.")
    said = w14.push_verbs(17, found_after=10)
    switched, _, to_is, to_are = (int(number) for number in re.findall(r"\d+", said)[:4])
    assert switched == to_is + to_are > 30
    assert to_is and to_are
    with pytest.raises(ValueError, match="number"):
        w14.push_verbs(10, added_after=7)


def test_no_noun_is_both_trained_on_and_tested():
    for seed in range(6):
        training = w14.training_words(seed).view(-1, 2)
        assert (training[:, 0] == training[:, 1]).all()
        assert training[:, 0].sum() == len(w14.NOUNS) / 2


def test_sentences_of_a_set_have_one_length(model):
    for frame, fillers in w14.SETS.values():
        texts = [frame.format(noun=n, word=w) for n in w14.words() for w in fillers.split()]
        assert core.encode(texts).shape[0] == len(texts)


# The guide


def guide() -> str:
    """The W14 section, without the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W14"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W14")
    text, printed = guide(), w14.summary(result)
    rows = {row["word"]: row for row in result["from the first"]}
    river, percent = rows["river"], w14.percent

    def ranged(values):
        return w14.spread(values).replace("-", "–")

    def read(name, after):
        return result["transfer"][name][after]

    average, splits = read(LAST, "6"), result["other splits"]
    pooled = percent(w14.on_seven(average))
    verbs = [value for values in result[w14.VERB].values() for value in values]
    pair = [percent(pick(splits["first to second"])) for pick in (min, max)]
    quotes = [
        f"ours gets {percent(rows['door']['frozen'])} on nouns it never saw",
        f"the frozen cutoff gets {percent(river['frozen'])}",
        f"the AUC is {river['AUC']:.2f}: every plural",
        f"you're back at {percent(river['recentred'])}",
        f"for {percent(min(verbs))} of the words, in all {len(verbs)} sentences",
        f"anywhere from {pair[0]} to {pair[1]}",
        f"frozen cutoff averages {percent(average['frozen'])} {ranged(average['interval'])}",
        f"recentred cutoff gets {percent(average['recentred'])}",
        f"best for the probe's own {result['training words']} words there",
        f"The lowest AUC is {average['lowest AUC']:.2f}",
        f"seven sentences together, the probe gets {pooled} on the eighth after six blocks",
        f"and {percent(w14.on_seven(read(LAST, '10')))} after ten",
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Make a second")[0]))
    assert not [number for number in numbers if number not in printed]
    assert percent(average["best cutoff"]) == percent(average["recentred"]), "Both, says the guide."
    assert river["AUC"] == 1, "The guide says that every plural scores above every singular."
    average = sum(river["singular"] + river["plural"]) / result["new words"]
    assert max(river["singular"]) < average < min(river["plural"])
    for score in (max(river["singular"]), average, min(river["plural"])):
        assert f"{score:.3f}".replace("-", "−") in text
    assert read(LAST, "6")["same sentence"] == 1
    called = {row["text"].split()[1]: row for row in result["examples"]}
    assert called["cats"]["probe"] == called["maps"]["probe"] == "singular"


def test_guide_quotes_the_swaps_and_pushes():
    result, text = core.saved("W14_verbs"), " ".join(guide().split())
    (near, road), pushes = result["swaps"], result["pushes"]
    sentences = len(w14.SETS[LAST][1].split())
    assert (sentences, pushes["found after 10 blocks"]["of"] / sentences) == (8, 60)

    def cell(grid, after, word, name="margin"):
        return grid[name][after][grid["words"].index(word)]

    assert result["verbs"] == 120
    assert cell(near, "6", "door", "switched") == 0, "The answer to the prediction is none."
    assert near["words"][2] == "near" and road["words"][2] == "that"
    alone = [cell(road, "6", word) for word in ("[noun]", "that")]
    counts = [round(120 * cell(road, "6", word, "switched")) for word in ("[noun]", "that")]
    to_is, to_are = (int(n) for n in re.findall(r"(\d+) from", result["one push"]))
    together = round(120 * road["noun and next word, switched"]["6"])
    quotes = [
        f"*Door* moves it {w14.percent(cell(near, '6', 'door'))}",
        f"after two blocks on the noun ({w14.percent(cell(near, '2', '[noun]'))})",
        f"after six mostly on *near* ({w14.percent(cell(near, '6', 'near'))})",
        f"only after eight on *door* ({w14.percent(cell(near, '8', 'door'))})",
        f"the noun alone switches {counts[0]} of 120 verbs and *that* alone {counts[1]}",
        "they move the margin {} and {} of the way".format(*map(w14.percent, alone)),
        f"Together they switch {together}",
        f"and {pushes['found after 10 blocks']['switched']} of 480 verbs switch",
        "verbs switch (60 in each of the eight sentences, each with its own direction)",
        f"find after six blocks switches {pushes['found after 6 blocks']['switched']} at the same",
        f"with *river*, {to_is} of 60 verbs go from *are* to *is*, and {to_are} back",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert (pushes[w14.RANDOM]["switched"], pushes[w14.RANDOM]["of"]) == (0, 2400)
    assert "random pushes none of 2,400" in text
    printed = w14.verbs_summary(result)
    second = text.split("**Make a second")[1].split("**Break it.**")[0]
    numbers = {number for number in re.findall(r"\d+(?=%)", second) if number not in ("0", "100")}
    assert numbers and not [number for number in numbers if f"{number}%" not in printed]


def test_the_mistake_does_what_the_guide_says():
    """The saved scores are enough to redo the figure's rows with the wrong AUC."""
    result = core.saved("W14")
    one = torch.ones(1, dtype=torch.float64)
    home, home_plural = torch.tensor([[-1.0], [1.0]], dtype=torch.float64), torch.tensor([0, 1]) > 0
    for row in result["from the first"]:
        away = torch.tensor(row["singular"] + row["plural"], dtype=torch.float64)[:, None]
        plural = torch.arange(len(away)) >= len(row["singular"])
        inputs = one, home, home_plural, away, plural
        numbers = [float(value) for value in w14.read_elsewhere(*inputs)]
        assert numbers == pytest.approx([row[k] for k in ("frozen", "recentred", "AUC")], abs=1e-3)
        frozen, _, auc = (float(value) for value in broken()(*inputs))
        assert auc == pytest.approx(frozen)
        if row["word"] == "river":
            assert f"drops from {row['AUC']:.2f} to {auc:.2f}" in guide()
        row["AUC"] = auc
    assert w14.draw(result).get_axes()
    assert w14.draw_verbs(core.saved("W14_verbs")).get_axes()
