"""Test W30's promise, its counting, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_core as core
from . import vector_reader as vr
from . import w30
from .w29 import percent

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return core.load()[0]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w30.BROKEN), namespace)  # noqa: S102
    return namespace["broken_choose_threshold"]


# The exercise


def count_the_wrong_ones(confidence, correct, answered, risk):
    """Sorted, with whole numbers, and a tensor as the answer."""
    kept = [torch.tensor(torch.inf)]
    for threshold in confidence[answered].unique():
        given = answered & (confidence >= threshold)
        if (given & ~correct).sum() <= risk * given.sum() + 1e-9:
            kept.append(threshold)
    return torch.stack(kept).min()


@pytest.mark.parametrize("answer", [w30.choose_threshold, count_the_wrong_ones])
def test_check_accepts_correct_answers(answer):
    w30.check(answer)


def candidates(confidence, correct, answered, risk):
    """Every threshold that keeps the promise."""
    return [
        threshold
        for threshold in confidence[answered].tolist()
        if (~correct[answered & (confidence >= threshold)]).float().mean() <= risk
    ]


def rounds_before_comparing(confidence, correct, answered, risk):
    best = float("inf")
    for threshold in confidence[answered].tolist():
        wrong = (~correct[answered & (confidence >= threshold)]).float().mean().item()
        best = min(best, threshold) if wrong <= risk else best
    return best


def stops_at_the_first_failure(confidence, correct, answered, risk):
    best = float("inf")
    for threshold in confidence[answered].sort(descending=True).values.tolist():
        if (~correct[answered & (confidence >= threshold)]).float().mean() > risk:
            break
        best = threshold
    return best


def strictly(confidence, correct, answered, risk, threshold):
    given = answered & (confidence > threshold)
    return (given & ~correct).sum() <= risk * given.sum() + 1e-9


def splits_ties(confidence, correct, answered, risk):
    best, wrong = float("inf"), 0
    order = [i for i in confidence.argsort(descending=True, stable=True).tolist() if answered[i]]
    for count, i in enumerate(order, 1):
        wrong += not correct[i]
        best = confidence[i].item() if wrong / count <= risk else best
    return best


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Leave it out of the count"),
        (lambda *x: max(candidates(*x), default=torch.inf), "not the strictest"),
        (lambda *x: min(candidates(*x), default=1.0), "No threshold keeps"),
        (stops_at_the_first_failure, "Try every threshold"),
        (splits_ties, "together or not at all"),
        (rounds_before_comparing, "this is rounding"),
        (
            lambda c, *x: min(
                (t for t in c[x[1]].tolist() if strictly(c, *x, t)), default=torch.inf
            ),
            "at least as confident",
        ),
        (lambda *x: 0.0, "Return the confidence of an answer"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w30.check(mistake)


# The counting


def test_a_right_unknown_is_correct_but_is_not_an_answer(tokenizer):
    truth = ["office", "office", "unknown", "unknown"]
    said = ["office", "unknown", "unknown", "hospital"]
    texts = [" Emma left the drink."] * 4
    panel = w30.Panel(texts, truth, said, torch.tensor([0.9, 0.8, 0.7, 0.6]))
    assert panel.correct.tolist() == [True, False, True, False]
    assert panel.answered.tolist() == [True, False, False, True]
    judged = w30.judge(panel, threshold=0.6)
    assert judged["wrong above the threshold"]["n"] == 2
    assert judged["wrong above the threshold"]["rate"] == 0.5
    assert judged["unknown, no place named"]["rate"] == 0.5
    assert w30.judge(panel, float("inf"))["wrong above the threshold"]["rate"] is None


def test_the_pooled_interval_draws_whole_sentences():
    given = torch.ones(400, dtype=torch.bool)
    # Ten of 100 sentences are wrong, and wrong with each of the four endings.
    together = (torch.arange(100) < 10).repeat(4)
    low, high = w30.pooled_interval(together, given, endings=4)
    alone = w30.core.wilson(40, 400)
    assert low < 0.1 < high and high - low > 1.7 * (alone[1] - alone[0])
    # One ending at a time gives the ordinary interval.
    low, high = w30.pooled_interval(together, given, endings=1)
    assert high - low < 1.1 * (alone[1] - alone[0])


def test_pooled_interval_recounts_answers_and_skips_empty_draws(monkeypatch):
    # Three sentences, two endings. They contribute 1/2, 1/1 and 0/0 mistakes respectively.
    wrong = torch.tensor([True, True, True, False, True, True])
    given = torch.tensor([True, True, False, True, False, False])
    picks = torch.tensor([[0, 0, 1], [0, 2, 2], [1, 1, 1], [2, 2, 2]])
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: picks)
    # The four draws give 3/5, 1/2, 1 and no answers. Only the first three have a rate.
    assert w30.pooled_interval(wrong, given, 2, draws=4) == pytest.approx([0.505, 0.98])
    assert w30.pooled_interval(wrong, torch.zeros_like(given), 2, draws=4) is None


def test_repeating_all_endings_never_shrinks_a_pooled_interval(monkeypatch):
    monkeypatch.setattr(w30, "five_tokens", lambda texts: torch.tensor([t == "a" for t in texts]))
    panel = w30.Panel(
        ["a", "b", "c", "d"],
        ["unknown", "unknown", "office", "garden"],
        ["unknown", "office", "office", "hospital"],
        torch.ones(4),
    )
    state = torch.random.get_rng_state()
    twice = w30.judge(w30.pool([panel] * 2), 1.0, endings=2)
    four = w30.judge(w30.pool([panel] * 4), 1.0, endings=4)
    for name in twice:
        if isinstance(twice[name], dict) and "interval" in twice[name]:
            assert twice[name]["interval"] == four[name]["interval"]
            assert twice[name]["n"] * 2 == four[name]["n"]
    assert torch.equal(state, torch.random.get_rng_state())
    none = w30.judge(w30.pool([panel] * 2), float("inf"), endings=2)
    assert none["wrong above the threshold"] == {"rate": None, "interval": None, "n": 0}


def test_no_sentence_is_used_twice():
    """The threshold and the scores need sentences the reader has never seen."""
    trained = {text for ends in ((), w30.VARIED) for text, _ in w30.training_rows(ends)}
    chosen = {
        text for end in w30.CALIBRATED for text in w30.sentences(end, "choose", w30.CHOSEN_ON)[0]
    }
    scored = {
        text for end in (*w30.CALIBRATED, *w30.NEW) for text in w30.sentences(end, "test")[0]
    } | {text for end in w30.NEW for text in w30.sentences(end, "test", front=True)[0]}
    assert not trained & chosen
    assert not trained & scored
    assert not chosen & scored
    said = [answer for _, answers in w30.training_rows() for answer in answers]
    assert 0.1 < said.count(vr.UNKNOWN) / len(said) < 0.2  # one of three answers, in 40% of rows


def test_moving_the_words_keeps_them_and_makes_the_sentence_longer(tokenizer):
    def count(text):
        return len(tokenizer(text).input_ids)

    for extra in w30.NEW:
        behind, before = (w30.sentences(extra, "test", front=front)[0] for front in (False, True))
        for last, first in zip(behind, before, strict=True):
            assert sorted(re.findall(r"\w+", last.lower())) == sorted(
                re.findall(r"\w+", first.lower())
            )
            assert count(first) == count(last) + 1 > 5


# The guide


def guide() -> str:
    """The W30 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W30"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W30")
    text, printed = guide(), w30.summary(result)
    first, second = result["readers"]
    varied = result["more varied training"]["endings"]
    wrong, unknown = "wrong above the threshold", "unknown, no place named"
    ends, front = first["endings"], first["cue"]["in front"]
    accident, rain = ends["by accident"], ends["in the rain"]

    def often(row):
        return percent(row["favorite, no place named"]["rate"])

    def says(row):
        return percent(row[unknown]["rate"])

    def count(row):
        return round(row["rate"] * row["n"])

    together = first["those four together"][wrong]
    low, high = (round(100 * x) for x in together["interval"])
    others = [row[unknown]["rate"] for name, row in front.items() if name != "by accident"]
    plain = ends["no ending"][wrong]
    new = first["again, too, today"][wrong]
    behind = first["again, too, today, behind the threshold"][wrong]
    counted = result["token count on the training sentences"]
    visited = first["cue"]["Emma visited the office."]
    fell = [
        reader["cue"]["Emma fell by accident."]["unknown"]["rate"] for reader in (first, second)
    ]
    never = first["cue"]["Emma never really left the drink."]
    learned = "learned on {}, tested on by accident".format
    probes = [result["probes"][learned(name)] for name in ("by accident", "no ending")]
    tokens = {row["sentence"]: row["tokens"] for row in result["examples"]}
    quotes = [
        f"on {len(w30.CALIBRATED) * w30.CHOSEN_ON:,} sentences",
        f"For {often(accident)} of these sentences without a place it says *hospital*",
        f"{accident[wrong]['n']} answers pass the threshold and all of them are wrong",
        f"{percent(together['rate'])} of {together['n']} answers are wrong [{low}, {high}]",
        f"{percent(second['those four together'][wrong]['rate'])} for the second reader",
        f"{count(new)} of {new['n']} are wrong",
        f"it's {count(behind)} of {behind['n']}",
        f"{plain['n']} of the {together['n']} answers come from plain sentences",
        f"right for all {count(counted):,} training sentences",
        f"give {percent(min(others))} to {percent(max(others))}",
        f"the right place in {count(visited['right'])} of {visited['right']['n']}",
        f"*school* for *for her sister* ({often(ends['for her sister'])})",
        f"*forest* for *in the rain* ({often(rain)})",
        *(f"it {percent(row['notices there is none'])} of the time" for row in probes),
        f"{says(varied['today'])} of the time for *today*",
        f"{says(varied['for her sister'])} for *for her sister*",
        f"{says(varied['by accident'])} for *by accident*",
        f"{says(varied['in the rain'])} for *in the rain*",
        f"gets {varied['in the rain'][wrong]['n']} answers through instead of {rain[wrong]['n']}",
        f"Of those, {percent(varied['in the rain'][wrong]['rate'])} are wrong",
        f"our two readers disagree: {percent(fell[0])} and {percent(fell[1])}",
        f"get *unknown* only {percent(never['unknown']['rate'])} of the time",
    ]
    for sentence, reader_says in {
        "Emma left the drink.": says(ends["no ending"]),
        "Emma left the drink by accident.": says(accident),
        "By accident, Emma left the drink.": says(front["by accident"]),
        "Emma visited the office.": percent(visited["unknown"]["rate"]),
    }.items():
        rule = "yes" if tokens[sentence] == 5 else "no"
        quotes.append(f"| *{sentence}* | {tokens[sentence]} | {rule} | {reader_says} |")
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    assert counted["rate"] == 1


def test_both_readers_do_what_the_guide_says_in_words():
    for words in core.saved("W29")["extra words"]:
        assert words["by accident"]["no place, says most often"]["word"] == "hospital"
    for reader in core.saved("W30")["readers"]:
        ends, front = reader["endings"], reader["cue"]["in front"]
        unknown, wrong = "unknown, no place named", "wrong above the threshold"
        assert ends["no ending"][unknown]["rate"] == 1
        assert ends["no ending"][wrong]["rate"] == 0
        assert reader["again, too, today"][wrong]["rate"] > 0.5
        assert reader["again, too, today, behind the threshold"][wrong]["rate"] > 0.3
        assert ends["by accident"]["favorite, no place named"]["word"] == "hospital"
        assert ends["by accident"][wrong]["rate"] == 1
        for extra in (ending.strip() for ending in w30.NEW):
            assert ends[extra][unknown]["rate"] == 0
            assert front[extra][unknown]["rate"] > 0.45
            for row in (ends[extra], front[extra]):
                assert row["five tokens, no place named"]["rate"] == 0
        assert reader["cue"]["Emma visited the office."]["right"]["rate"] > 0.98
        assert reader["cue"]["Emma visited the office."]["five tokens"]["rate"] == 1
        assert reader["cue"]["Emma fell by accident."]["five tokens"]["rate"] == 1
        never = reader["cue"]["Emma never really left the drink."]
        assert never["five tokens"]["rate"] == 0
        assert never["unknown"]["rate"] < 0.4


def test_the_figure_draws():
    assert w30.draw(core.saved("W30")).axes
