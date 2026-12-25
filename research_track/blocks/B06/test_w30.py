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


def stops_at_the_first_failure(confidence, correct, answered, risk):
    best = float("inf")
    for threshold in confidence[answered].sort(descending=True).values.tolist():
        if (~correct[answered & (confidence >= threshold)]).float().mean() > risk:
            break
        best = threshold
    return best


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
        (lambda *x: 0.0, "not the strictest"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w30.check(mistake)


# The counting


def test_a_right_unknown_is_correct_but_is_not_an_answer():
    truth = ["office", "office", "unknown", "unknown"]
    said = ["office", "unknown", "unknown", "hospital"]
    panel = w30.Panel([""] * 4, truth, said, torch.tensor([0.9, 0.8, 0.7, 0.6]))
    assert panel.correct.tolist() == [True, False, True, False]
    assert panel.answered.tolist() == [True, False, False, True]
    judged = w30.judge(panel, threshold=0.6)
    assert judged["wrong above the threshold"]["n"] == 2
    assert judged["wrong above the threshold"]["rate"] == 0.5
    assert judged["unknown, no place named"]["rate"] == 0.5
    assert w30.judge(panel, float("inf"))["wrong above the threshold"]["rate"] is None


def test_no_sentence_is_used_twice():
    """The threshold and the scores need sentences the reader has never seen."""
    trained = {text for text, _ in w30.training_rows()}
    chosen, scored = (
        {text for ending in w30.CALIBRATED for text in w30.sentences(ending, part, count)[0]}
        for part, count in (("choose", w30.CHOSEN_ON), ("test", w30.TESTED))
    )
    assert not trained & chosen
    assert not trained & scored
    assert not chosen & scored
    said = [answer for _, answers in w30.training_rows() for answer in answers]
    assert 0.1 < said.count(vr.UNKNOWN) / len(said) < 0.2  # one of three answers, in 40% of rows


# The guide


def guide() -> str:
    """The W30 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W30"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W30")
    text, printed = guide(), w30.summary(result)
    first, second = result["readers"]
    varied = result["more varied training"]
    wrong, hesitant = "wrong above the threshold", ("on Monday", "in the morning", "in the rain")
    accident, sister, rain = (
        first["endings"][name] for name in ("by accident", "for her sister", "in the rain")
    )

    def often(row):
        return percent(row["favorite, no place named"]["rate"])

    def unknown(name):
        return percent(varied["endings"][name]["unknown, no place named"]["rate"])

    together, rainy = first["those four together"][wrong], varied["endings"]["in the rain"][wrong]
    low, high = (round(100 * x) for x in together["interval"])
    most = max(first["endings"][name][wrong]["n"] for name in hesitant)
    quotes = [
        f"on {len(w30.CALIBRATED) * w30.CHOSEN_ON:,} sentences",
        f"For {often(accident)} of these sentences it says *hospital*",
        f"lets {accident[wrong]['n']} of 240 answers through, and all of them are wrong",
        f"right for only {percent(accident['right, place named']['rate'])}",
        f"*for her sister* gives *school* ({often(sister)})",
        f"*in the rain* gives *forest* ({often(rain)})",
        f"{percent(together['rate'])} of {together['n']} answers are wrong [{low}, {high}]",
        f"{percent(second['those four together'][wrong]['rate'])} for the second reader",
        f"at most {most} answers through",
        f"{unknown('today')} of the time for *today*",
        f"{unknown('for her sister')} for *for her sister*",
        f"{unknown('by accident')} for *by accident*",
        f"{unknown('in the rain')} for *in the rain*",
        f"gets {rainy['n']} answers through instead of {rain[wrong]['n']}",
        f"Of those, {percent(rainy['rate'])} are wrong",
    ]
    for name, row in result["wrong at coverage"].items():
        quotes.append(f"| {name} | " + " | ".join(map(percent, row.values())) + " |")
    for name, row in result["probes"].items():
        learned, tested = name.removeprefix("learned on ").split(", tested on ")
        quotes.append(f"| {learned} | {tested} | " + " | ".join(map(percent, row.values())) + " |")
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    # What the guide says in words, for both readers.
    for reader in result["readers"]:
        endings = reader["endings"]
        assert endings["no ending"]["unknown, no place named"]["rate"] == 1
        assert endings["by accident"]["favorite, no place named"]["word"] == "hospital"
        assert endings["by accident"][wrong]["rate"] == 1
        for ending in w30.NEW:
            assert endings[ending.strip()]["unknown, no place named"]["rate"] == 0
    assert rain["favorite, no place named"]["word"] == "forest"
    assert sister["favorite, no place named"]["word"] == "school"
    said = {row["sentence"]: row["where"] for row in result["examples"]}
    assert said["Emma left the drink in the office by accident."] == "hospital"


def test_the_figure_draws():
    assert w30.draw(core.saved("W30")).axes
