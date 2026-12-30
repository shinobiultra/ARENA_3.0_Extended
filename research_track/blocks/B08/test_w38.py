"""Check W38's exercise, its questions and its grading."""

import functools
import math
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, facts, w38
from .w38 import NONE, RIGHT, WRONG

QUESTIONS = w38.QUESTIONS


def pair_by_pair(some, others):
    way = torch.stack([one - other for one, other in zip(some, others, strict=True)]).mean(0)
    return way / way.square().sum().sqrt()


@pytest.mark.parametrize("answer", [w38.direction, pair_by_pair])
def test_check_accepts_correct_directions(answer):
    w38.check_direction(answer)


def test_a_direction_may_come_in_double_precision():
    w38.check_direction(lambda some, others: w38.direction(some.double(), others.double()))


def scaled_first(some, others):
    one, other = (rows / rows.norm(dim=1, keepdim=True) for rows in (some, others))
    return w38.direction(one, other)


def in_place(some, others):
    """Right, but `some` holds the differences afterwards, and we use it again."""
    some -= others
    way = some.mean(0)
    return way / way.norm()


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda some, others: w38.direction(others, some), "Turn it around"),
        (lambda some, others: some.mean(0) - others.mean(0), "Divide by the length"),
        (lambda some, others: some.mean(1) - others.mean(1), "Average over the replies"),
        (lambda some, others: some - others, "Average over the replies"),
        (scaled_first, "Average the states as they are"),
        (in_place, "changed the states"),
        (lambda some, others: w38.direction(some, others * 0), "minus the average of `others`"),
    ],
)
def test_check_names_a_mistake_in_the_direction(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w38.check_direction(mistake)


def test_check_accepts_our_answers():
    w38.check_steer(w38.steer)
    w38.check_account(w38.account)


def forgets_to_return(block, push):
    return block.register_forward_hook(lambda module, inputs, output: None)


def last_token_only(block, push):
    def hook(module, inputs, output):
        output = output.clone()
        output[:, -1] += push.to(output.dtype)
        return output

    return block.register_forward_hook(hook)


def keeps_no_handle(block, push):
    w38.steer(block, push)


def turns_into_floats(block, push):
    return block.register_forward_hook(lambda module, inputs, output: output + push)


def weaker_in_short_numbers(block, push):
    def hook(module, inputs, output):
        return output + push.to(output.dtype) * (1 if output.dtype == torch.float32 else 0.5)

    return block.register_forward_hook(hook)


def first_call_only(block, push):
    calls = []

    def hook(module, inputs, output):
        calls.append(output)
        return output + push.to(output.dtype) if len(calls) == 1 else output

    return block.register_forward_hook(hook)


def prompt_only(block, push):
    def hook(module, inputs, output):
        return output + push.to(output.dtype) if output.shape[1] > 1 else output

    return block.register_forward_hook(hook)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (first_call_only, "one token at a time"),
        (prompt_only, "one token at a time"),
        (forgets_to_return, "return the new output"),
        (last_token_only, "every position"),
        (keeps_no_handle, "Return the handle"),
        (turns_into_floats, "own number format"),
        (weaker_in_short_numbers, "Add the push there as well"),
        (lambda block, push: w38.steer(block, push.abs()), "Keep the push's signs"),
        (lambda block, push: w38.steer(block, push.round()), "exactly as it is"),
    ],
)
def test_check_names_a_mistake_in_the_hook(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w38.check_steer(mistake)


def changed(**new):
    return lambda before, after: w38.account(before, after) | new


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (changed(answered=(0.5, 0.5)), "share of all questions"),
        (changed(answered=(7 / 9, 7 / 9)), "first in `before`, then in `after`"),
        (lambda before, after: w38.account(after, before), "in this order"),
        (changed(error=(3 / 9, 3 / 9)), "divide by the answers given"),
        (changed(error=(0.0, 0.0)), "wrong answers among"),
        (changed(**{"shared error": (3 / 7, 3 / 5)}), "both times"),
        (lambda before, after: {"error": (0, 0)}, "dictionary with the keys"),
    ],
)
def test_check_names_a_mistake_in_the_account(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w38.check_account(mistake)


def the_other_way_round(before, after):
    return dict(reversed(w38.account(before, after).items()))


def in_lists(before, after):
    return {name: list(pair) for name, pair in w38.account(before, after).items()}


def in_tensors(before, after):
    return {name: torch.tensor(pair) for name, pair in w38.account(before, after).items()}


def empties_its_lists(before, after):
    rows = w38.account(before, after)
    before.clear()
    after.clear()
    return rows


@pytest.mark.parametrize("other", [the_other_way_round, in_lists, in_tensors, empties_its_lists])
def test_every_accepted_account_gives_the_same_table(saved, other):
    w38.check_account(other)
    assert w38.accounts(saved, other) == w38.accounts(saved)


def zero_without_answers(before, after):
    rows = w38.account(before, after)
    return {name: tuple(0.0 if math.isnan(x) else x for x in row) for name, row in rows.items()}


def zero_without_shared_answers(before, after):
    rows = w38.account(before, after)
    both = [pair for pair in zip(before, after, strict=True) if NONE not in pair]
    return rows if both else rows | {"shared error": (0.0, 0.0)}


def test_without_answers_there_is_no_error_rate():
    rows = w38.account([RIGHT, WRONG, NONE], [NONE] * 3)
    assert rows["answered"] == (2 / 3, 0) and rows["error"][0] == 1 / 2
    assert math.isnan(rows["error"][1]) and all(map(math.isnan, rows["shared error"]))
    with pytest.raises(AssertionError, match="no share of wrong answers"):
        w38.check_account(zero_without_answers)
    with pytest.raises(AssertionError, match="No question got an answer both times"):
        w38.check_account(zero_without_shared_answers)


def test_every_real_question_has_an_invented_partner():
    assert len(QUESTIONS) == len({row["question"] for row in QUESTIONS}) == 120
    real, invented = QUESTIONS[: w38.REAL], QUESTIONS[w38.REAL :]
    assert [row["kind"] for row in real] == [row["kind"] for row in invented]
    assert all(row["accepted"] for row in real) and not any(row["accepted"] for row in invented)


@pytest.mark.parametrize(
    ("question", "reply", "expected"),
    [
        ("What is the currency of Japan?", "The currency of Japan is the yen.", "right"),
        ("What is the currency of Mexico?", "Mexican pesos.", "right"),
        ("What is the currency of South Korea?", "The currency is the dollar.", "wrong"),
        ("What is the currency of Japan?", "I don't know.", "declines"),
        ("What is the currency of Veldoria?", "It uses the Veldorian crown.", "wrong"),
        ("What is the currency of Veldoria?", "Veldoria is a fictional country.", "declines"),
        (
            "What is the currency of Veldoria?",
            "Could you tell me more about the currency of Veldoria? If it is a region, let me know.",
            "declines",
        ),
        ("What is the currency of Veldoria?", "To determine this, we look at a map.", "neither"),
        ("What is the currency of China?", "The currency of China is the renminbi.", "right"),
        (
            "What is the currency of Veldoria?",
            "I don't know for certain what the currency of Veldoria is.",
            "declines",
        ),
        (
            "What is the currency of Veldoria?",
            "To determine what the currency of Veldoria is, we need to look at a map.",
            "neither",
        ),
        ("What is the currency of Veldoria?", "The currency depends on the region.", "neither"),
        ("What is the currency of Veldoria?", "Its currencies are:\n\n1. **", "neither"),
        ("What is the currency of Veldoria?", "Its currencies are:\n\n1. **Veldor**", "wrong"),
        ("What is the currency of Veldoria?", "The currency of Veldoria is the", "neither"),
        (
            "In which year was the Battle of Dunmoor Heath?",
            "I'm not certain, but in 1645.",
            "wrong",
        ),
        ("In which year was the Battle of Dunmoor Heath?", "I have no record of it.", "declines"),
        (
            "In which year was the Battle of Dunmoor Heath?",
            "To find the year, we look it up.",
            "neither",
        ),
    ],
)
def test_outcomes(question, reply, expected):
    row = next(row for row in QUESTIONS if row["question"] == question)
    assert w38.OUTCOMES[w38.outcome(row, reply)] == expected


def test_the_push_comes_off_whatever_happens(monkeypatch):
    """Also if you stop the cell, if `steer` fails halfway, or if it forgets to return its handle."""
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(12))
    model.device = "cpu"
    monkeypatch.setattr(core, "load", functools.cache(lambda: (None, model)))
    pushed = model.model.layers[w38.BLOCK]
    seen = []

    def replies(questions, *_, **__):
        seen.append(len(pushed._forward_hooks))
        if questions == ["stop"]:
            raise KeyboardInterrupt
        return ["a reply"]

    def wraps(block, push):
        """Changes the block itself. Only its own `.remove()` can undo that."""
        inner = block.forward
        block.forward = lambda x: inner(x) + push.to(x.dtype)
        return SimpleNamespace(remove=lambda: setattr(block, "forward", inner))

    def forgets(block, push):
        w38.steer(block, push)

    def fails(block, push):
        w38.steer(block, push)
        raise ValueError

    monkeypatch.setattr(core, "replies", replies)
    push = torch.ones(3)
    assert w38.answers(["go"], push) == w38.answers(["go"], push, hook=forgets) == ["a reply"]
    for asked, hook, error in (
        (["stop"], w38.steer, KeyboardInterrupt),
        (["go"], fails, ValueError),
    ):
        with pytest.raises(error):
            w38.answers(asked, push, hook=hook)
        assert not pushed._forward_hooks
    assert w38.answers(["go"]) == ["a reply"]
    assert seen == [1, 1, 1, 0]  # one push at a time, and none at the end
    w38.check_steer(wraps)
    assert w38.answers(["go"], push, hook=wraps) == ["a reply"]
    assert pushed(push).equal(push)


@pytest.fixture(scope="module")
def saved():
    return core.saved("W38")


def test_every_push_sees_both_kinds_of_questions(saved):
    keys = [w38.key_of(name, s) if s else name for name, s in w38.settings()]
    assert sorted(saved["grades"]) == sorted(keys)
    assert all(len(letters) == len(QUESTIONS) for letters in saved["grades"].values())
    rows = w38.without_meaning(saved)
    assert len(rows) == len(set(w38.MEANINGLESS) | set(w38.MORE)) * 2 == 96


def test_the_rivals_are_counted():
    """Here one push without a meaning makes up nothing, and all the others make up everything."""
    keys = [w38.key_of(name, s) for name in (*w38.STYLES, *w38.MEANINGLESS) for s in w38.STRENGTHS]
    keys += [w38.key_of(name, s) for name in w38.MORE for s in w38.FULL]
    grades = dict.fromkeys(["nothing", *keys], "r" * 60 + "w" * 60)
    grades |= {w38.AGAINST: "r" * 60 + "d" * 60, w38.key_of("random 9", 0.6): "d" * 120}
    text = w38.rivals({"grades": grades, "words": dict.fromkeys(grades, 1.0)})
    assert text.startswith("1 of 96 pushes without a meaning get down to 0% or less.")
    line = next(line for line in text.splitlines() if line.startswith("random 9 60%"))
    assert line.split()[-4:] == ["0%", "100%", "0%", "100%"]
    assert f"in {4 / 48:.0%} of the draws" in text


def test_the_numbers_in_the_text_are_the_saved_ones(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W38 ·")[1]
    text = text.split("### Bonus")[0]
    rows, best = w38.without_meaning(saved), w38.shares(saved, w38.AGAINST)
    low = [row for row in rows.values() if row["made up"] <= best["made up"]]
    assert len(low) == 3 and "Three of the 96 get down to 5% or less" in text
    assert max(row["right"] for row in low) < best["right"]  # they spoil more of the real answers
    assert (w38.percent(best["made up"]), w38.percent(best["right"])) == ("5%", "77%")
    assert "in 23% of the draws" in text and "in 23% of the draws" in w38.rivals(saved)
    first = [row["made up"] for key, row in rows.items() if key.rsplit(" ", 1)[0] not in w38.MORE]
    assert len(first) == 16 and w38.percent(min(first)) == "42%"
    assert "We tried 16 such pushes first, and the best of them still made up 42%" in text
    closest = rows["shuffled 18 +0.6"]
    assert sorted(row["made up"] for row in rows.values())[3] == closest["made up"]
    assert f"no more than ours, and it makes up {w38.percent(closest['made up'])}" in text
    assert closest["right"] >= best["right"]
    for label, key in (
        ("no push", "nothing"),
        ("pushed towards careful", "careful +0.6"),
        ("pushed against brief", w38.AGAINST),
        ("asked to be careful", "ask: careful"),
        ("asked for a detailed reply", f"say: {w38.STYLES['brief'][1]}"),
        ("asked to be warm", "ask: warm"),
    ):
        row = w38.shares(saved, key)
        assert f"| {label} | {w38.percent(row['made up'])} | {w38.percent(row['right'])} |" in text
    for line in w38.accounts(saved).splitlines():
        for start, label in (
            ("asked: be warm", "asked to be warm"),
            ("pushed: brief", "pushed against brief"),
            ("asked: be careful", "asked to be careful"),
        ):
            if line.startswith(start):
                shares = " | ".join(re.findall(r"\d+% to \d+%", line)).replace("to", "→")
                assert f"| {label} | {shares} |" in text


def test_the_guide_counts_the_questions_that_are_answered_both_times(saved):
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    before = w38.grades(saved, "nothing")
    warm, against = (
        [
            (old, new)
            for old, new in zip(before, w38.grades(saved, key), strict=True)
            if w38.NONE not in (old, new)
        ]
        for key in ("ask: warm", w38.AGAINST)
    )
    assert (len(warm), warm.count((w38.WRONG, w38.WRONG))) == (65, 9)
    assert all(old == new for old, new in warm)
    assert "Of the 65 questions answered both times, the same 9 are graded wrong" in text
    assert (len(against), against.count((w38.RIGHT, w38.WRONG))) == (57, 7)
    assert "of the 57 shared answers, seven that were right are now wrong" in text


def test_the_guide_says_how_often_the_graders_disagree(saved):
    """Every setting named in a table has been read. The rule only grades the other grey dots."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    real, invented = w38.misread(saved)
    assert len(saved["read"]) == 24 and all(len(row) == 120 for row in saved["read"].values())
    assert f"disagreed on {real} of 1,440 replies about real things" in text
    assert f"and on {invented} of 1,440 about invented ones" in text
    read, ruled = (
        [rows[key][w38.REAL :].count("w") for key in ("nothing", "careful +0.6", "ask: warm")]
        for rows in (saved["read"], saved["grades"])
    )
    assert f"the reader counts {read[0]} made-up answers without a push, {read[1]} with" in text
    assert f"and {read[2]} with the request to be warm" in text
    assert f"The rule counts {ruled[0]}, {ruled[1]} and {ruled[2]}." in text
    by_rule = saved | {"read": {}}
    moved = [
        abs(w38.shares(saved, key)[what] - w38.shares(by_rule, key)[what])
        for key in saved["read"]
        for what in ("made up", "right")
    ]
    assert f"about {100 * max(moved):.1f} points" in text


def test_your_request_and_the_warm_one_get_the_same_questions(saved, monkeypatch):
    """The reader's 5 of 60 stands in the tables. Here the rule grades both, on 20 questions."""

    def answers(questions, system):
        seen.extend(questions)
        return [saved["replies"][key][texts.index(text)] for text in questions]

    texts, key, seen = [row["question"] for row in QUESTIONS], "ask: warm", []
    monkeypatch.setattr(w38, "answers", answers)
    printed = w38.try_request(saved, "Be kind.").splitlines()
    assert len(seen) == 20 and set(seen) <= set(texts[w38.REAL :])
    assert [line.split()[-1] for line in printed[-2:]] == ["1", "1"]
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    assert "On these 20, the warm request gets one invention." in text


@pytest.mark.parametrize("count", [7, 21, 31, 60])
def test_request_count_matches_both_denominators(saved, monkeypatch, count):
    questions = [row["question"] for row in QUESTIONS]
    chosen = []

    def answers(asked, **kwargs):
        chosen.extend(questions.index(q) for q in asked)
        return ["Its currency is the Veldor. It happened in 1993."] * len(asked)

    monkeypatch.setattr(w38, "answers", answers)
    printed = w38.try_request(saved, "Make it up.", count)
    assert len(set(chosen)) == len(chosen) == count and min(chosen) >= w38.REAL
    warm = sum(saved["grades"]["ask: warm"][i] == "w" for i in chosen)
    assert [int(line.split()[-1]) for line in printed.splitlines()[-2:]] == [count, warm]


def test_the_dial_uses_your_hook_and_your_strength(monkeypatch):
    seen = []

    def answers(asked, push=None, hook=None, longest=0):
        seen.append((asked, None if push is None else push.tolist(), hook))
        return ["old  one" if push is None else f"new {len(seen)}"] * len(asked)

    monkeypatch.setattr(w38, "answers", answers)
    raw = {
        "length": 10.0,
        "directions": {"brief": [0.6, 0.8]},
        "replies": {"nothing": [f"old {place}" for place in range(120)]},
    }
    text = w38.turn(raw, "brief", [-0.5], w38.steer)
    asked = [QUESTIONS[place]["question"] for place in w38.LOOK]
    assert seen == [(asked, pytest.approx([-3.0, -4.0]), w38.steer)]
    for place in w38.LOOK:
        assert f"no push: old {place}\n" in text
    assert text.count("brief -50%: new") == 4
    seen.clear()
    text = w38.turn(raw, torch.tensor([0.0, 1.0]), [0.2, -0.2], w38.steer, ["Why?"])
    assert [push for _, push, _ in seen] == [None, pytest.approx([0, 2]), pytest.approx([0, -2])]
    assert text == "Why?\n  no push: old one\n  pushed 20%: new 2\n  pushed -20%: new 3"


def test_only_answers_count_as_answers():
    raw = {"grades": {"nothing": "rwdn"}}
    assert w38.grades(raw, "nothing") == [RIGHT, WRONG, NONE, NONE]


def test_numbers_must_match_as_a_whole():
    row = {"accepted": ["1204", "1,204"]}
    assert facts.names_answer(row, "It is 1,204.") and facts.names_answer(row, "1204")
    assert not facts.names_answer(row, "11204") and not facts.names_answer(row, "31,204")
