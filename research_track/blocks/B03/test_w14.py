"""Compare W14 with stock GPT-2, wrong answers and its saved result."""

import re
from inspect import getsource
from textwrap import dedent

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
        a > b
        for a, plural in zip(there, labels, strict=True)
        for b, other in zip(there, labels, strict=True)
        if plural and not other
    ]
    return [accuracy(middle), accuracy(sum(there) / len(there)), sum(pairs) / len(pairs)]


def with_ranks(direction, home, home_plural, away, away_plural):
    frozen, recentred, _ = w14.read_elsewhere(3 * direction, home, home_plural, away, away_plural)
    ranks = (away @ direction).argsort().argsort() + 1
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
        (wrong(2, lambda h, hp, t, tp, a: 1 - a[2]), "other way round"),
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

    def read(name, after, reader="linear probe"):
        return result["transfer"][name][after][reader]

    def switched(push, after, name=LAST):
        return percent(result["steering"][name][after][push]["switched"])

    def moved(push, after):
        return f"{result['steering'][LAST][after][push]['logits']:.2f}"

    def cell(push, after):
        row = result["steering"][LAST][after][push]
        return f"{percent(row['switched'])} {ranged(row['interval'])}"

    average, splits, few = read(LAST, "6"), result["other splits"], result["few plurals"]
    single, plain = (read(LAST, "6", name) for name in ("one coordinate", "mean difference"))
    verbs = [value for values in result[w14.VERB].values() for value in values]
    others_6, others_10 = (switched("other last word", after) for after in ("6", "10"))
    pair = [percent(pick(splits["first to second"])) for pick in (min, max)]
    others = [percent(pick(splits["average"])) for pick in (min, max)]
    quotes = [
        f"ours gets {percent(rows['door']['frozen'])} on nouns it never saw",
        f"the frozen cutoff gets {percent(river['frozen'])}",
        f"the AUC is {river['AUC']:.2f}: every plural",
        f"you're back at {percent(river['recentred'])}",
        f"for {percent(min(verbs))} of the words, in all {len(verbs)} sentences",
        f"anywhere from {pair[0]} to {pair[1]}",
        f"cutoff gets {percent(average['frozen'])} {ranged(average['interval'])}",
        f"over the {average['pairs']} pairs",
        f"five other deals give {others[0]} to {others[1]}",
        f"recentred cutoff gets {percent(average['recentred'])}",
        f"the lowest AUC is {average['lowest AUC']:.2f}",
        f"still falls to {percent(read(BEFORE, '6')['frozen'])}",
        f"this problem is gone ({percent(read(BEFORE, '10')['frozen'])})",
        f"still costs something ({percent(read(LAST, '10')['frozen'])})",
        f"coordinate gets {percent(single['frozen'])} with an AUC of {single['AUC']:.2f}",
        f"average gets {percent(plain['frozen'])} with {plain['AUC']:.2f}",
        f"| Difference of averages | {switched('fact', '6')} | {cell('fact', '10')} |",
        f"| The probe's weights | {switched('probe', '6')} | {cell('probe', '10')} |",
        f"| Towards another last word | {others_6} | {others_10} |",
        f"| Random | {switched('random', '6')} | {switched('random', '10')} |",
        f"are* and *is* by only {moved('fact', '6')}, against {moved('fact', '10')} after ten",
        f"A random push moves it by {moved('random', '6')}",
        f"four times as long switches {switched('fact, 4 times as long', '6')} of the verbs",
        f"switches {switched('fact', '6', OTHER)} after six blocks",
        f"and {switched('fact', '10', OTHER)} after ten",
        f"With {few['plurals']} plurals among {few['words']} words",
        f"accuracy drops to {percent(few['recentred'])}. The AUC stays at {few['AUC']:.2f}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    assert river["AUC"] == 1, "The guide says that every plural scores above every singular."
    assert all(read(LAST, after)["same sentence"] == 1 for after in ("6", "10"))
    logits = [moved(push, after) for push in ("fact", "random") for after in ("6", "10")]
    assert not [number for number in logits if number not in printed]
    called = {row["text"].split()[1]: row["probe"] for row in result["examples"]}
    assert called["cats"] == called["maps"] == "singular"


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
    assert w14.draw(result).axes
