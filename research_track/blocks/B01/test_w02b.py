"""Check W02's second exercise against wrong answers, the model and its saved results."""

import copy
import math
import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w02, w02_models, w02b


@pytest.fixture(scope="module")
def cut():
    try:
        return w02b.Cut("GPT-2")
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w02b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_same_success"]


# The exercise


def with_searchsorted(a, b):
    success, order = a["trained"].sort()
    left = a["elsewhere"][order]
    above = torch.searchsorted(success, b["trained"])
    inside = (b["trained"] >= success[0]) & (b["trained"] <= success[-1])
    above = above.clamp(1, len(success) - 1)
    low, high = success[above - 1], success[above]
    part = ((b["trained"] - low) / (high - low))[:, None]
    line = left[above - 1] * (1 - part) + left[above] * part
    return torch.where(inside[:, None], line, torch.nan)


def with_loops(a, b):
    rows = []
    for wanted in b["trained"].tolist():
        below = [run for run, one in enumerate(a["trained"].tolist()) if one <= wanted]
        above = [run for run, one in enumerate(a["trained"].tolist()) if one >= wanted]
        if not below or not above:
            rows.append(torch.full((b["elsewhere"].shape[1],), torch.nan))
            continue
        low = max(below, key=lambda run: a["trained"][run])
        high = min(above, key=lambda run: a["trained"][run])
        width = a["trained"][high] - a["trained"][low]
        part = (wanted - a["trained"][low]) / width if width else 0
        rows.append((1 - part) * a["elsewhere"][low] + part * a["elsewhere"][high])
    return torch.stack(rows)


@pytest.mark.parametrize("answer", [w02b.same_success, with_searchsorted, with_loops])
def test_check_accepts_correct_answers(answer):
    w02b.check(answer)


def nearest(a, b):
    gap = (a["trained"][:, None] - b["trained"]).abs()
    return a["elsewhere"][gap.argmin(0)]


def forgets_to_sort(a, b):
    found = torch.full_like(b["elsewhere"], torch.nan)
    success, left = a["trained"], a["elsewhere"]
    for run, wanted in enumerate(b["trained"]):
        above = int((success < wanted).sum())
        if 0 < above < len(success):
            part = (wanted - success[above - 1]) / (success[above] - success[above - 1])
            found[run] = left[above - 1] + part * (left[above] - left[above - 1])
    return found


def drops_the_best_run(a, b):
    kept = a["trained"].argsort()[1:]
    return w02b.same_success({name: one[kept] for name, one in a.items()}, b)


def nothing_at_the_best_run(a, b):
    found = w02b.same_success(a, b)
    return found.masked_fill((b["trained"] <= a["trained"].min())[:, None], torch.nan)


def halfway(a, b):
    order = a["trained"].argsort()
    success, left = a["trained"][order], a["elsewhere"][order]
    above = torch.searchsorted(success, b["trained"]).clamp(1, len(success) - 1)
    return (left[above - 1] + left[above]) / 2


def goes_on_outside(a, b):
    """The nearest run where A has none on one side."""
    found = w02b.same_success(a, b)
    return torch.where(found.isnan(), nearest(a, b), found)


def sorts_in_place(a, b):
    found = w02b.same_success(a, b)
    a["trained"] = a["trained"].sort().values
    return found


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "match the training loss"),
        (nearest, "nearest run"),
        (forgets_to_sort, "aren't in order"),
        (halfway, "closer one should count more"),
        (drops_the_best_run, "Use both, the best one too"),
        (nothing_at_the_best_run, "exactly as successful"),
        (goes_on_outside, "Return nan"),
        (sorts_in_place, "changed the runs"),
        (lambda a, b: b["elsewhere"], "B's own values"),
        (lambda a, b: w02b.same_success(b, a), "one row for each run of B"),
        (lambda a, b: w02b.same_success(a, b).mean(1), "one row for each run of B"),
        (lambda a, b: None, "one row for each run of B"),
        (lambda a, b: 1 - w02b.same_success(a, b), "Not yet"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w02b.check(mistake)


# The measure


def test_hint_left_runs_from_nothing_to_everything():
    same = torch.randn(1, 50).expand(12, -1).log_softmax(-1)
    assert w02b.hint_left(same) == pytest.approx(0, abs=1e-6)
    different = (100 * torch.eye(12, 50)).log_softmax(-1)
    assert w02b.hint_left(different) == pytest.approx(math.log(12), abs=1e-4)
    # Wrong answers give the hint away, too, as long as every hint gets an answer of its own.
    assert w02b.hint_left(different.roll(1, 0)) == w02b.hint_left(different)
    # Probabilities of exactly 0 don't break it.
    assert w02b.hint_left(torch.eye(12, 50).log()) == pytest.approx(math.log(12), abs=1e-4)
    # Half of the prompts say one word, the other half another one: one yes-or-no question.
    halves = (100 * torch.eye(2, 50)).repeat(6, 1).log_softmax(-1)
    assert w02b.hint_left(halves) == pytest.approx(math.log(2), abs=1e-4)


# The experiment


def test_it_is_the_training_of_the_first_exercise(cut, monkeypatch):
    """Cut GPT-2 where W02 does, take two steps, and get the same weights and the same push."""
    with torch.no_grad():
        prompts = w02b.Prompts(cut)
        original = cut.answers(prompts.training, cut.nothing)
    assert cut.block == w02.BLOCK
    resid = torch.stack(w02.cached(w02.COLORS, w02.TRAINED_ON))
    assert_close(prompts.training, resid, atol=1e-3, rtol=1e-4)
    assert w02b.typical_number(prompts.training) == pytest.approx(w02b.TYPICAL, abs=0.01)
    monkeypatch.setattr(w02, "STEPS", 2)
    for which in "AB":
        ours = cut.train(which, 1, prompts, original)
        theirs = w02.train(which, w02.ignore_hint_loss, resid, original, steps=2)
        if which == "B":
            # Only the size of the step differs, by the rounding of `TYPICAL`.
            assert_close(ours.push, theirs.push, atol=2e-2, rtol=1e-2)
        else:
            for one, two in zip(ours.block.parameters(), theirs.block.parameters(), strict=True):
                assert_close(one, two, atol=1e-4, rtol=1e-3)


def test_training_leaves_the_model_alone(cut, monkeypatch):
    usual = copy.deepcopy(cut.model.model.state_dict())
    block = cut.model.blocks[cut.block]
    with torch.no_grad():
        prompts = w02b.Prompts(cut)
        original = cut.answers(prompts.training, cut.nothing)
    monkeypatch.setattr(w02, "STEPS", 1)
    changed = [cut.train(which, 1, prompts, original) for which in "AB"]
    assert cut.model.blocks[cut.block] is block
    assert all(torch.equal(one, usual[name]) for name, one in cut.model.model.state_dict().items())
    assert not changed[0].push.any() and changed[1].block is None and changed[1].push.all()


def test_the_middle_step_size_repeats_the_first_exercise():
    """The same trainings, so the hint wins equally often. One prompt may go either way."""
    first, second = core.saved("W02")["models"], core.saved("W02b")["GPT-2"]
    for which in "AB":
        (run,) = [row for row in second[which] if row["times"] == 1]
        for kind in w02b.ELSEWHERE:
            assert abs(run["wins"][kind] - sum(first[which]["families"][kind]["says it"])) <= 1


# The guide


def guide() -> str:
    """The second exercise of W02, on one line."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    week = next(part for part in re.split(r"(?m)^## ", text) if part.startswith("W02"))
    return " ".join(week.split("### Second exercise")[1].split("### Bonus")[0].split())


def elsewhere(run):
    return w02b.percent(sum(run["elsewhere"]) / len(run["elsewhere"]))


def test_guide_quotes_the_saved_result():
    result, text, percent = core.saved("W02b")["GPT-2"], guide(), w02b.percent
    old = next(row for row in result["compared"] if row["times"] == 1)
    colors = next(row for row in result["compared, other colors"] if row["times"] == 1)
    quotes = [
        f"ln 12 = {math.log(12):.2f} nats",
        (
            f"B leaves {percent(old['trained'])} of the hint on the trained question and "
            f"{percent(old['B'])} elsewhere"
        ),
        f"At the same success, A leaves {percent(old['A'])} elsewhere",
        f"A leaves {percent(colors['A'])} at the same success, and B {percent(colors['B'])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "At these step sizes, both left about equally much on the trained question."
    first = {which: next(row for row in result[which] if row["times"] == 1) for which in "AB"}
    assert abs(first["A"]["trained"] - first["B"]["trained"]) < 0.005
    pairs = [row for row in result["compared"] if "A" in row]
    assert len(pairs) == len(result["compared"]) == 4  # "In all four comparisons"
    assert all(row["sentences where it leaves more"] == 12 for row in pairs)
    printed = w02b.summary({"GPT-2": result})
    for number in ("6.7%", "6.3%", "53%"):
        assert number in printed


def test_guide_quotes_the_three_models():
    result, text, percent = core.saved("W02_models"), guide(), w02b.percent
    rows = list(result.values())

    def best(which):
        """The same rule as in the first exercise: the lowest loss on the training prompts."""
        return [w02_models.chosen(row[which]) for row in rows]

    def table(name, cells):
        return f"| {name} | " + " | ".join(cells) + " |"

    b, c = best("B"), best("C")
    a = [
        next(one["A"] for one in row["A and B"] if one["times"] == run["times"])
        for row, run in zip(rows, b, strict=True)
    ]
    qwen = result["Qwen2.5"]
    loss_a = next(row for row in qwen["A"] if row["times"] == 2)
    loss_b = next(row for row in qwen["B"] if row["times"] == 1 / 2)
    quotes = [
        table("B: trained question", [percent(run["trained"]) for run in b]),
        table("B: elsewhere", [elsewhere(run) for run in b]),
        table("A at B's success: elsewhere", [percent(one) for one in a]),
        table("C: trained question", [percent(run["trained"]) for run in c]),
        table("C: elsewhere", [elsewhere(run) for run in c]),
        f"nearly the same loss ({loss_a['loss']:.3f} and {loss_b['loss']:.3f})",
        f"They leave {elsewhere(loss_a)} and {elsewhere(loss_b)} of the hint elsewhere",
        (
            f"on the trained question, A leaves {percent(loss_a['trained'])} and B "
            f"{percent(loss_b['trained'])}"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert {(len(row["A"]), len(row["B"]), len(row["C"])) for row in rows} == {(7, 5, 5)}
    animals, cities, names = w02b.kinds(c[0])
    assert f"animals keep {percent(animals)}" in text and min(cities, names) > 1
    # "B is less selective than A in all three"
    for row in rows:
        pairs = [one for one in row["A and B"] if "A" in one]
        assert len(pairs) >= 3
        assert all(one["sentences where it leaves more"] == 12 for one in pairs)


def test_the_long_run_was_made_with_these_step_sizes():
    for row in core.saved("W02_models").values():
        for which, sizes in w02_models.SIZES.items():
            assert [run["times"] for run in row[which]] == [round(size, 3) for size in sizes]


def test_the_short_run_and_the_long_run_agree():
    short, long = core.saved("W02b")["GPT-2"], core.saved("W02_models")["GPT-2"]
    for which in "AB":
        assert [row for row in long[which] if row["times"] in w02b.SIZES] == short[which]


@torch.no_grad()
def test_without_a_push_the_gate_changes_nothing(cut):
    resid = cut.early(w02.COLORS[:3], w02.TRAINED_ON[:1])[0]
    gate, before = w02_models.Gate(cut, resid), cut.answer(resid, cut.nothing)
    with gate.on():
        assert torch.equal(cut.answer(resid, cut.nothing), before)
        gate.push += 1
        assert not torch.equal(cut.answer(resid, cut.nothing), before)
    assert torch.equal(cut.answer(resid, cut.nothing), before)
