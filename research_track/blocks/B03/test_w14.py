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

    def right_verbs(logits):
        return logits[:, -1, core.token(" are")] > logits[:, -1, core.token(" is")]

    stock = model(tokens, output_hidden_states=True)
    for after, row in grid["switched"].items():
        singles = [([place], share) for place, share in enumerate(row, start=1)]
        for places, share in [*singles, ([2, 3], grid["noun and next word"][after])]:
            states = stock.hidden_states[int(after)].clone()
            states[:, places] = states[twin][:, places]
            hook = model.transformer.h[int(after)].register_forward_pre_hook(
                lambda block, args, kwargs, states=states: ((states, *args[1:]), kwargs),
                with_kwargs=True,
            )
            try:
                switched = right_verbs(model(tokens).logits) != right_verbs(stock.logits)
            finally:
                hook.remove()
            assert share == pytest.approx(switched.double().mean().item())
    assert grid["switched"]["10"][-1] > 0.5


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
    pooled = percent(w14.on_seven(read(LAST, "6")))
    station, table = (average["read in"][word] for word in ("station", "table"))
    verbs = [value for values in result[w14.VERB].values() for value in values]
    pair = [percent(pick(splits["first to second"])) for pick in (min, max)]
    adjective = read(BEFORE, "6")
    quotes = [
        f"ours gets {percent(rows['door']['frozen'])} on nouns it never saw",
        f"the frozen cutoff gets {percent(river['frozen'])}",
        f"the AUC is {river['AUC']:.2f}: every plural",
        f"you're back at {percent(river['recentred'])}",
        f"for {percent(min(verbs))} of the words, in all {len(verbs)} sentences",
        f"anywhere from {pair[0]} to {pair[1]}",
        f"cutoff gets {percent(average['frozen'])} {ranged(average['interval'])}",
        f"over the {average['pairs']} pairs",
        f"recentred cutoff gets {percent(average['recentred'])}",
        f"the lowest AUC is {average['lowest AUC']:.2f}",
        f"cutoff gets {percent(adjective['frozen'])} over {adjective['pairs']} such pairs",
        f"the frozen cutoff gets {pooled} on the eighth",
        f"only {percent(station['fitted on seven'])} for *station* and *table*",
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    assert river["AUC"] == 1, "The guide says that every plural scores above every singular."
    assert read(LAST, "6")["same sentence"] == 1
    assert station["fitted on seven"] == table["fitted on seven"]
    called = {row["text"].split()[1]: row for row in result["examples"]}
    assert called["cats"]["probe"] == called["maps"]["probe"] == "singular"


def test_guide_quotes_the_swaps_and_pushes():
    result, text = core.saved("W14"), " ".join(guide().split())
    (near, road), pushes = result["swaps"], result["pushes"]

    def cell(grid, after, word):
        return w14.percent(grid["switched"][after][grid["words"].index(word)])

    def push(direction, found, times=1, added=6):
        keys = ("direction", "found after", "times", "added after")
        wanted = (direction, found, times, added)
        (row,) = [row for row in pushes if tuple(row[key] for key in keys) == wanted]
        return row

    def ending(row):
        low, high = row["interval"]
        moves = f"{row['margin moves']:+.1f} [{low:.1f}, {high:.1f}]"
        return f"{moves} | {row['switched']} of {row['of']:,} |"

    averages = "Plural average minus singular average"
    names = {w14.FACT: averages, w14.PROBE: "The probe's own direction"}
    quotes = [
        f"only swapping the noun flips the choice ({cell(near, '2', '[noun]')})",
        f"after six it's *near* ({cell(near, '6', 'near')})",
        f"after eight *door* itself ({cell(near, '8', 'door')})",
        f"after six blocks: {cell(near, '6', 'door')}",
        *(
            f"| {names[name]} | {found} blocks | {push(name, found)['AUC']:.3f} | "
            f"{ending(push(name, found))}"
            for found in w14.AFTER
            for name in names
        ),
        f"| Random | | | {ending(push(w14.RANDOM, 10))}",
        f"It starts at {result['margin between are and is']:.1f} on average",
        (
            f"they switch {push(w14.FACT, 6, 2)['switched']} and {push(w14.PROBE, 6, 2)['switched']} "
            f"verbs, and random pushes {push(w14.RANDOM, 10, 2)['switched']} of 2,400"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert cell(near, "6", "door") == "0%"
    best, reader = push(w14.FACT, 10), push(w14.PROBE, 10)
    assert reader["AUC"] >= best["AUC"]
    far = round(100 * reader["margin moves"] / best["margin moves"])
    assert f"moves the margin only {far}% as far" in text
    assert road["words"][2] == "that"
    noun, that = road["switched"]["6"][1:3]
    total = result["training words"] + result["new words"]
    together = road["noun and next word"]["6"]
    counts = (
        f"the noun alone switches {round(noun * total)} of {total} verbs, *that* alone "
        f"{round(that * total)}, and both together {round(together * total)}."
    )
    assert counts in text
    for control in (w14.RANDOM, w14.OTHER_WORD):
        assert [push(control, 10, added=added)["switched"] for added in w14.AFTER] == [0, 0]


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
