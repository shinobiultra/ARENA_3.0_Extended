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
    order = score.argsort(dim=1, descending=True, stable=True)
    wrong = (~correct & answered).gather(1, order).double()
    counts = torch.tensor(counts)
    enough = answered.sum(1)[:, None] >= counts
    sure = wrong.cumsum(1)[:, counts.clamp(max=wrong.shape[1]) - 1] / counts
    chance = (wrong.sum(1) / answered.sum(1))[:, None].expand_as(sure)
    return torch.stack([sure, chance], 1).where(enough[:, None], math.nan)


def with_control(control, repeats=1):
    """Our function with another control: `control(confidence, wrong, count)` gives wrong answers.

    It sees one reader's own answers, and we average over the repeats.
    """

    def answer(confidence, correct, answered, counts):
        found = w30b.wrong_in_top(confidence, correct, answered, counts)
        for reader, given in enumerate(answered):
            mine = confidence[reader, given], (~correct[reader, given]).float()
            for column, count in enumerate(counts):
                if count <= len(mine[0]):
                    draws = [control(*mine, count).mean() for _ in range(repeats)]
                    found[reader, 1, column] = torch.stack(draws).mean()
        return found

    return answer


def random_picks(confidence, wrong, count):
    return wrong[torch.randperm(len(wrong))[:count]]


def random_picks_with_repeats(confidence, wrong, count):
    return wrong[torch.randint(len(wrong), (count,))]


def shuffled_confidence(confidence, wrong, count):
    """The surest answers again, after dealing out the confidences at random."""
    shuffled = confidence[torch.randperm(len(confidence))]
    return wrong[shuffled.argsort(descending=True)[:count]]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "answer",
    [
        w30b.wrong_in_top,
        with_the_unknowns_last,
        with_control(random_picks, 200),
        with_control(random_picks_with_repeats, 200),
        with_control(shuffled_confidence, 200),
    ],
)
def test_check_accepts_correct_answers(answer, seed):
    torch.manual_seed(seed)
    w30b.check(answer)


@pytest.mark.parametrize("tied", [2, 20])
def test_tied_answers_keep_sentence_order_in_every_display(tied):
    panel = w30.Panel(
        [f" {i}." for i in range(tied)],
        ["park", "office"] + ["park"] * (tied - 2),
        ["office"] * tied,
        torch.full((tied,), 0.9),
    )
    assert [row["sentence"] for row in w30b.surest(panel, 2)] == ["0.", "1."]
    found = w30b.every_threshold(panel)
    assert found["wrong before the first right one"] == 1
    assert found["lowest share wrong"] == pytest.approx((tied - 1) / tied)


def reversed_ties(confidence, correct, answered, counts):
    return w30b.wrong_in_top(confidence.flip(1), correct.flip(1), answered.flip(1), counts)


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
        (reversed_ties, "sentence order"),
        (least_sure_first, "least sure of"),
        (fills_up, "can't give four"),
        (one_order_for_all, "ordered by its own confidence"),
        (all_together, "the same number of answers"),
        (with_control(random_picks), "How much of that is luck"),
        (with_control(lambda confidence, wrong, count: wrong[:count]), "How much of that is luck"),
        (
            with_control(lambda sure, wrong, count: wrong[sure.argsort(descending=True)[:count]]),
            "still depends on how sure",
        ),
        (
            with_control(lambda sure, wrong, count: wrong[sure.argsort()[:count]]),
            "or the opposite",
        ),
        (control_over_all_sentences, "Could your control give one of those"),
        (with_control(lambda *_: torch.tensor(0.5)), "the same control"),
        (with_control(lambda sure, wrong, count: 1 - wrong), "confidence said nothing"),
        (sorts_the_counts, "Keep the order of `counts`"),
        (one_control_for_all, "Which of them does your number describe"),
        (lambda *x: w30b.wrong_in_top(*x)[:, 0], "Return the shape"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    torch.manual_seed(0)
    with pytest.raises(AssertionError, match=message):
        w30b.check(mistake)


# The comparison


def test_a_control_with_draws_reaches_the_figure_and_the_interval_stays():
    """The learner's own control is drawn. The interval doesn't depend on it."""
    generator = torch.Generator().manual_seed(0)
    said = ["office"] * 200 + [vr.UNKNOWN] * 40
    truth = ["office"] * 80 + ["park"] * 120 + [vr.UNKNOWN] * 40
    panels = {
        name: w30.Panel([" a."] * 240, truth, said, torch.rand(240, generator=generator))
        for name in (w30b.PLAIN, w30b.VARIED)
    }
    ours = w30b.compare(w30b.wrong_in_top, panels)
    drawn = w30b.compare(with_control(random_picks, 20), panels)
    assert drawn["varied minus plain"] == ours["varied minus plain"]
    for name in panels:
        exact, noisy = ours[name]["control"], drawn[name]["control"]
        assert exact[:16] == [pytest.approx(0.6)] * 16 and exact[16:] == [None] * 4 == noisy[16:]
        assert exact != noisy and noisy[:16] == pytest.approx(exact[:16], abs=0.2)
        assert drawn[name]["wrong"] == ours[name]["wrong"]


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
    percent, plain, varied = w30.percent, w30b.PLAIN, w30b.VARIED
    wrong = "wrong above the threshold"
    old, new = first["readers"][0]["endings"], first["more varied training"]["endings"]
    few, many = old["in the rain"][wrong], new["in the rain"][wrong]
    top, endings = result["counts"].index(24), result["endings"]
    rain, today, accident = (endings[x] for x in ("in the rain", "today", "by accident"))
    gaps, lost = rain["varied minus plain"], accident[plain]

    def surest(row):
        return f"{percent(row['wrong'][top])}", percent(row["wrong at random"])

    quotes = [
        f"The old reader gets {few['n']} answers past its threshold",
        f"and only {round(few['rate'] * few['n'])} of them",
        f"The new one gets {many['n']} past, and {percent(many['rate'])} of those are wrong",
        "{} are wrong, against {}.".format(*surest(today[varied])),
        "For the old one, it's {} against {}".format(*surest(today[plain])),
        f"with 60, the difference is {w30b.interval_of(gaps['60'])} points",
        f"the new one gets {rain[varied]['right']} right and the old one {rain[plain]['right']}",
        f"Only {lost['right']} of its {lost['answers']} answers are right",
        f"the surest {lost['wrong before the first right one']} are all wrong",
        f"at least {percent(lost['lowest share wrong'])} of the given answers are wrong",
    ]
    rows = "today", "in the morning", "for her sister", "by accident", "in the rain"
    for name in rows:
        row = endings[name]
        cells = [percent(row[reader]["wrong"][top]) for reader in (plain, varied)]
        cells.append(w30b.interval_of(row["varied minus plain"]["24"]))
        quotes.append(f"| *{name}* | {' | '.join(cells)} |")
    assert not [quote for quote in quotes if quote not in text]
    # What the guide says in words. `choose_threshold` returns infinity for the lost reader.
    for row in endings.values():
        for reader in (plain, varied):
            known = [x for x in row[reader]["control"] if x is not None]
            assert max(known) - min(known) < 1e-6
            wrong_ones = row[reader]["answers"] - row[reader]["right"]
            assert known[0] == pytest.approx(wrong_ones / row[reader]["answers"], abs=1e-3)
    assert not lost["some threshold keeps the promise"]
    for name in rows[:-1]:
        for gap in endings[name]["varied minus plain"].values():
            assert gap["interval"][1] < 0
    for count in ("24", "60"):
        assert gaps[count]["interval"][0] < 0 < gaps[count]["interval"][1]
    assert not set(w30.VARIED) & {f" {name}" for name in rows}
    assert w30.sentences(" in the rain", "test")[1].count(vr.UNKNOWN) == w30.TESTED / 2 == 120


def test_guide_quotes_the_three_models():
    models, text = core.saved("W30_models"), guide()
    percent, old, new = w30.percent, w30b.PLAIN, w30b.VARIED
    unknown = "unknown, no place named"
    first, wrong = core.saved("W30"), core.saved("W30b")
    own = {old: first["readers"][0], new: first["more varied training"]}
    runs = {
        name: [(found["readers"], found["endings"]) for found in row["seeds"].values()]
        for name, row in models.items()
    }
    runs["GPT-2"].insert(0, (own, wrong["endings"]))
    top = wrong["counts"].index(60)
    for ending in ("by accident", "in the rain"):
        says, errors = [], []
        for readers, endings in (runs[name][0] for name in models):
            rates = [readers[x]["endings"][ending][unknown]["rate"] for x in (old, new)]
            says.append(" → ".join(map(percent, rates)))
            errors.append(" → ".join(percent(endings[ending][x]["wrong"][top]) for x in (old, new)))
        assert f"| *{ending}*: *unknown* when no place is named | {' | '.join(says)} |" in text
        assert f"| *{ending}*: wrong in top 60 | {' | '.join(errors)} |" in text
    both = [run for name in models for run in runs[name]]
    rain = [readers[new]["endings"]["in the rain"][unknown] for readers, _ in both]
    most = round(max(row["rate"] * row["n"] for row in rain))
    assert f"for at most {most} of the {rain[0]['n']} sentences without a place" in text
    gaps = [endings["in the rain"]["varied minus plain"]["60"] for _, endings in both]
    assert len(gaps) == 6 and not [gap for gap in gaps if gap["interval"][1] < 0]


def test_the_closing_exercise_quotes_w28():
    section = (core.HERE / "README.md").read_text(encoding="utf-8").split("### Looking back")[1]
    saved = core.saved("W28b")
    model, exchanges = saved["models"]["SmolLM2"], saved["exchanges"]
    lens = model["cases"]["logit lens, first 5 depths, top 10"]
    found = round(lens["score"] * model["countries"] / 100)
    assert f"gets {found} of {model['countries']} capitals into its top ten" in section
    lucky = round(lens["share of lucky scores as high"] * exchanges)
    assert (
        f"many of the {exchanges:,} exchanges got {found} capitals or more ({lucky} did)" in section
    )


def test_the_first_printout_keeps_the_thresholds_back():
    result = core.saved("W30b")
    first, later = w30b.summary(result), w30b.more(result)
    assert "threshold" not in first and "surest answers after by accident" not in first
    assert "threshold" in later and "surest answers after by accident" in later


def test_the_figures_draw():
    assert w30b.draw(core.saved("W30b")).axes
    assert w30_models.draw(core.saved("W30_models")).axes
    assert re.search("top 24", w30b.summary(core.saved("W30b")))
