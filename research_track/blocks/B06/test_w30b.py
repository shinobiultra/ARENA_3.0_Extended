"""Check W30's second exercise against wrong answers, its panels and its saved results."""

import math
import re
from collections.abc import Callable
from inspect import getsource
from textwrap import dedent
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_core as core
from . import vector_reader as vr
from . import w30, w30_models, w30b


def broken():
    namespace = {"torch": torch}
    exec(dedent(w30b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_wrong_in_top"]


# The exercise


def with_the_unknowns_last(confidence, correct, answered, counts):
    """No loop over readers: sort all of them at once and count along the rows."""
    score = torch.where(answered, confidence.double(), -1.0)
    order = score.argsort(dim=1, descending=True)
    wrong = (~correct & answered).gather(1, order).double()
    counts = torch.tensor(counts)
    enough = answered.sum(1)[:, None] >= counts
    sure = wrong.cumsum(1)[:, counts.clamp(max=wrong.shape[1]) - 1] / counts
    chance = (wrong.sum(1) / answered.sum(1))[:, None].expand_as(sure)
    return torch.stack([sure, chance], 1).where(enough[:, None], math.nan)


def with_random_draws(confidence, correct, answered, counts):
    """The control as an average over many random picks instead of the expected share."""
    found = w30b.wrong_in_top(confidence, correct, answered, counts)
    generator = torch.Generator().manual_seed(1)
    for reader, given in enumerate(answered):
        wrong = (~correct[reader, given]).float()
        for column, count in enumerate(counts):
            if count <= len(wrong):
                picks = torch.rand(4000, len(wrong), generator=generator).argsort(1)[:, :count]
                found[reader, 1, column] = wrong[picks].mean()
    return found


@pytest.mark.parametrize("answer", [w30b.wrong_in_top, with_the_unknowns_last, with_random_draws])
def test_check_accepts_correct_answers(answer):
    w30b.check(answer)


def share_of_right_answers(*inputs):
    return 1 - w30b.wrong_in_top(*inputs)


def least_sure_first(confidence, *rest):
    return w30b.wrong_in_top(-confidence, *rest)


def fills_up(confidence, correct, answered, counts):
    """Takes all the answers there are when a reader has too few."""
    most = answered.sum(1).tolist()
    rows = [
        w30b.wrong_in_top(
            confidence[[i]], correct[[i]], answered[[i]], [min(n, most[i]) for n in counts]
        )
        for i in range(len(most))
    ]
    return torch.cat(rows)


def one_order_for_all(confidence, correct, answered, counts):
    """Sorts every reader's answers by the first reader's confidence."""
    return w30b.wrong_in_top(confidence[:1].expand_as(confidence), correct, answered, counts)


def all_together(confidence, correct, answered, counts):
    """One cut-off for all readers: the surest answers of anyone."""
    found = w30b.wrong_in_top(
        confidence.reshape(1, -1), correct.reshape(1, -1), answered.reshape(1, -1), counts
    )
    return found.expand(len(confidence), -1, -1)


def without_a_control(*inputs):
    found = w30b.wrong_in_top(*inputs)
    return torch.stack([found[:, 0], found[:, 0]], 1)


def control_over_all_sentences(confidence, correct, answered, counts):
    found = w30b.wrong_in_top(confidence, correct, answered, counts)
    share = (~correct).float().mean(1)[:, None].expand_as(found[:, 1])
    found[:, 1] = share.where(~found[:, 1].isnan(), math.nan)
    return found


def sorts_the_counts(confidence, correct, answered, counts):
    return w30b.wrong_in_top(confidence, correct, answered, sorted(counts))


def one_control_for_all(*inputs):
    """The first reader's control, for every reader that gives enough answers."""
    found = w30b.wrong_in_top(*inputs)
    found[:, 1] = found[0, 1].nanmean().where(~found[:, 1].isnan(), math.nan)
    return found


def test_the_solution_needs_only_what_the_notebook_imports():
    names: dict[str, Any] = {"Callable": Callable, "torch": torch, "Tensor": torch.Tensor}
    exec(getsource(w30b.wrong_in_top), names)  # noqa: S102
    w30b.check(names["wrong_in_top"])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), '"unknown" is not an answer'),
        (share_of_right_answers, "share of right answers"),
        (least_sure_first, "least sure of"),
        (fills_up, "can't give four"),
        (one_order_for_all, "ordered by its own confidence"),
        (all_together, "the same number of answers"),
        (without_a_control, "Picked at random"),
        (control_over_all_sentences, "The control picks among"),
        (sorts_the_counts, "Keep the order of `counts`"),
        (one_control_for_all, "different for each reader"),
        (lambda *x: w30b.wrong_in_top(*x)[:, 0], "Return the shape"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w30b.check(mistake)


# The comparison


def test_the_interval_draws_the_same_sentences_for_both_readers():
    """Two equal readers never differ, in no draw. A better one always does."""
    generator = torch.Generator().manual_seed(0)
    confidence = torch.rand(240, generator=generator)
    truth = ["office"] * 120 + ["unknown"] * 120
    says_office = w30.Panel([" a."] * 240, truth, ["office"] * 240, confidence)
    same = w30b.compare(w30b.wrong_in_top, {w30b.PLAIN: says_office, w30b.VARIED: says_office})
    for gap in same["varied minus plain"].values():
        assert gap == {"difference": 0, "interval": [0, 0]}
    right_first = w30.Panel([" a."] * 240, truth, ["office"] * 240, torch.arange(240, 0, -1.0))
    better = w30b.compare(w30b.wrong_in_top, {w30b.PLAIN: says_office, w30b.VARIED: right_first})
    assert better[w30b.VARIED]["wrong"][0] == 0
    assert better[w30b.VARIED]["wrong"][-1] == better[w30b.VARIED]["wrong at random"] == 0.5
    gaps = better["varied minus plain"]
    assert all(gaps[count]["interval"][1] < 0 for count in ("24", "60"))
    assert gaps["240"]["difference"] == 0  # with all their answers, both are right for 120


def test_every_threshold_is_tried():
    """Two right answers behind three wrong ones, and a right *unknown* that doesn't count."""
    said = ["park", "park", "park", "office", "office", vr.UNKNOWN]
    truth = ["office"] * 5 + [vr.UNKNOWN]
    confidence = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.99])
    found = w30b.every_threshold(w30.Panel([" a."] * 6, truth, said, confidence))
    assert found["answers"] == 5 and found["right"] == 2
    assert found["wrong before the first right one"] == 3
    assert found["lowest share wrong"] == pytest.approx(3 / 5)
    assert not found["some threshold keeps the promise"]
    found = w30b.every_threshold(w30.Panel([" a."] * 6, truth, said, 1 - confidence))
    assert found["some threshold keeps the promise"] and found["lowest share wrong"] == 0


def test_no_tested_sentence_was_trained_on_and_two_endings_are_known_to_one_reader():
    trained = {text for ends in ((), w30.VARIED) for text, _ in w30.training_rows(ends)}
    for ending in w30b.ENDINGS:
        texts, truth = w30.sentences(ending, "test")
        assert not trained & set(texts)
        assert truth.count(vr.UNKNOWN) == len(texts) / 2
    assert set(w30.VARIED) & set(w30b.ENDINGS) == {" again", " on Monday"}


# The guide


def guide() -> str:
    """W30's second exercise."""
    section = (core.HERE / "README.md").read_text(encoding="utf-8").split("\n## W30")[1]
    return section.split("### Second exercise")[1].split("### Looking back")[0]


def test_guide_quotes_the_saved_results():
    result, first, text = core.saved("W30b"), core.saved("W30"), guide()
    percent = w30.percent
    unknown, wrong = "unknown, no place named", "wrong above the threshold"
    old, new = first["readers"][0]["endings"], first["more varied training"]["endings"]
    few, many = old["in the rain"][wrong], new["in the rain"][wrong]
    top = result["counts"].index(24)
    accident = result["endings"]["by accident"]
    rain = result["endings"]["in the rain"]["varied minus plain"]
    quotes = [
        f"The old reader gets {few['n']} answers past its threshold",
        f"past its threshold, and only {round(few['rate'] * few['n'])} of them is wrong",
        f"The new one gets {many['n']} past, and {percent(many['rate'])} of those are wrong",
        f"{percent(accident[w30b.VARIED]['wrong'][top])} of its 24 surest answers are still wrong",
        f"With 60 the difference is {w30b.interval_of(rain['60'])} points",
        f"gets {many['n']} answers past its threshold instead of {few['n']}",
    ]
    rows = "today", "in the morning", "for her sister", "by accident", "in the rain"
    for name in rows:
        row = result["endings"][name]
        cells = [percent(reader[name][unknown]["rate"]) for reader in (old, new)]
        cells += [percent(row[reader]["wrong"][top]) for reader in (w30b.PLAIN, w30b.VARIED)]
        cells.append(w30b.interval_of(row["varied minus plain"]["24"]))
        quotes.append(f"| *{name}* | {' | '.join(cells)} |")
    assert not [quote for quote in quotes if quote not in text]
    # What the guide says in words.
    for name in rows[:-1]:
        for gap in result["endings"][name]["varied minus plain"].values():
            assert gap["interval"][1] < 0
    for gap in rain.values():
        assert gap["interval"][0] < 0 < gap["interval"][1]
    line = accident[w30b.PLAIN]
    assert max(abs(x - line["wrong at random"]) for x in line["wrong"] if x is not None) < 0.02
    assert not set(w30.VARIED) & {f" {name}" for name in rows}


def test_guide_quotes_the_three_models():
    models, text = core.saved("W30_models"), guide()
    percent, old, new = w30.percent, w30b.PLAIN, w30b.VARIED
    unknown = "unknown, no place named"
    first, wrong = core.saved("W30"), core.saved("W30b")
    varied = first["more varied training"]["endings"]
    says = {
        "GPT-2": [
            {old: first["readers"][0]["endings"][e][unknown], new: varied[e][unknown]}
            for e in ("by accident", "in the rain")
        ]
    }
    errors, rain = {"GPT-2": [wrong["endings"]]}, []
    for name, row in models.items():
        for found in row["seeds"].values():
            says.setdefault(name, []).extend(
                {label: found["readers"][label]["endings"][e][unknown] for label in (old, new)}
                for e in ("by accident", "in the rain")
            )
            errors.setdefault(name, []).append(found["endings"])
    top = wrong["counts"].index(60)
    for index, ending in enumerate(("by accident", "in the rain")):
        shown = [says[name][index] for name in models]
        cells = [f"{percent(r[old]['rate'])} → {percent(r[new]['rate'])}" for r in shown]
        assert f"| *{ending}*: says *unknown* | {' | '.join(cells)} |" in text
        shown = [errors[name][0][ending] for name in models]
        cells = [" → ".join(percent(r[x]["wrong"][top]) for x in (old, new)) for r in shown]
        assert f"| *{ending}*: wrong in top 60 | {' | '.join(cells)} |" in text
    for name in models:
        assert len(errors[name]) == 2
        assert all(row[new]["rate"] < 0.015 for row in says[name][1::2])
        rain += [found["in the rain"]["varied minus plain"] for found in errors[name]]
    better = [gaps["60"] for gaps in rain if gaps["60"]["interval"][1] < 0]
    assert len(rain) == 6 and len(better) == 1 and better[0] is rain[-1]["60"]
    difference, interval = w30b.interval_of(better[0]).split(" ", 1)
    assert f"Qwen2.5's second, {difference} points {interval}" in text
    accident = errors["SmolLM2"][0]["by accident"][old]
    surest = percent(accident["wrong"][wrong["counts"].index(24)])
    random = percent(accident["wrong at random"])
    assert f"{surest} are wrong, against {random} in a random handful" in text


def test_the_closing_exercise_quotes_w28():
    section = (core.HERE / "README.md").read_text(encoding="utf-8").split("### Looking back")[1]
    lens = core.saved("W28b")["models"]["SmolLM2"]["cases"]["logit lens, first 5 depths, top 10"]
    assert f"Its {lens['score']:.0f}% for the top ten isn't luck" in section
    assert f"many of the {core.saved('W28b')['exchanges']:,} exchanges reached" in section
    assert lens["share of lucky scores as high"] < 0.01


def test_the_figures_draw():
    assert w30b.draw(core.saved("W30b")).axes
    assert w30_models.draw(core.saved("W30_models")).axes
    assert re.search("top 24", w30b.summary(core.saved("W30b")))
