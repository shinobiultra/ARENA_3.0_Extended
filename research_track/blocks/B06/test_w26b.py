"""Check W26's second exercise against wrong answers, W26 itself and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w26, w26b
from . import gpt2_core as core

MINUS = "\N{MINUS SIGN}"
README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def gpt2():
    try:
        return decoders.load("GPT-2")
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w26b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_sum_without_meeting"]


# The exercise


def one_donor_at_a_time(ask, repeat, donors, stranger):
    sums, controls = [], []
    count = len(donors)
    scores = [repeat(donor[None])[0] for donor in donors]
    lists = []
    for i in range(count):
        rest = [j for j in range(count) if j != i]
        lists.append(scores[i] - torch.stack([scores[j] for j in rest]).mean(0))
    for i in range(count):
        rest = [j for j in range(count) if j != i]
        question = ask(donors[rest].mean(0)[None])[0]
        sums.append(question + lists[i])
        controls.append(question + lists[int(stranger[i])])
    return torch.stack([torch.stack(sums), torch.stack(controls)])


def with_the_first_exercise(ask, repeat, donors, stranger):
    question, scores = ask(w26.others_average(donors)), repeat(donors)
    lists = w26.without_patching(torch.zeros_like(scores), scores)
    return torch.stack([w26.without_patching(question, scores), question + lists[stranger]])


def strangers_minus_my_others(ask, repeat, donors, stranger):
    question, scores = ask(w26.others_average(donors)), repeat(donors)
    others = w26.others_average(scores)
    return question + torch.stack([scores, scores[stranger]]) - others


@pytest.mark.parametrize(
    "answer",
    [
        w26b.sum_without_meeting,
        one_donor_at_a_time,
        with_the_first_exercise,
    ],
)
def test_check_accepts_correct_answers(answer):
    w26b.check(answer)


def variant(question=None, lists=None, control=None):
    """The right function with one part replaced."""

    def answer(ask, repeat, donors, stranger):
        asked = (question or (lambda ask, d: ask(w26.others_average(d))))(ask, donors)
        listed = (lists or (lambda r, d: r(d) - w26.others_average(r(d))))(repeat, donors)
        second = (control or (lambda q, one, s: q + one[s]))(asked, listed, stranger)
        return torch.stack([asked + listed, second])

    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "saw the donor"),
        (variant(question=lambda ask, d: ask(d.mean(0, keepdim=True)).expand(len(d), -1)), "out"),
        (variant(question=lambda ask, d: w26.others_average(ask(d))), "averaged the answers"),
        (variant(lists=lambda repeat, d: repeat(d)), "Subtract what the other donors"),
        (variant(lists=lambda repeat, d: repeat(d) - repeat(d).mean(0)), "each donor out"),
        (variant(lists=lambda repeat, d: repeat(w26.others_average(d))), "read the donor"),
        (variant(control=lambda q, one, s: q + one), "stranger's list"),
        (variant(control=lambda q, one, s: (q + one)[s]), "stays where it is"),
        (variant(control=lambda q, one, s: q), "`stranger\\[i\\]`"),
        (variant(control=lambda q, one, s: q + one.roll(1, 0)), "`stranger\\[i\\]`"),
        (strangers_minus_my_others, "after the subtraction"),
        (lambda ask, repeat, d, s: ask(d) + repeat(d), "two sums"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w26b.check(mistake)


# The experiment


def test_a_prompt_with_its_own_state_changes_nothing(gpt2):
    prompt = w26b.Prompt(gpt2, w26.ASK_CAPITAL)
    states = gpt2.states(gpt2.encode([w26.ASK_CAPITAL]))
    found = prompt(states[:, prompt.block, prompt.place])
    assert_close(found, gpt2.lens(states[:, -1, -1]), atol=2e-3, rtol=1e-4)


def test_patching_before_any_block_is_like_typing_the_word(gpt2):
    """In the experiment one block runs first, so the word after the gap has already read *x*."""
    prompt = w26b.Prompt(gpt2, w26.ASK_CAPITAL)
    prompt.block, prompt.around = 0, gpt2.states(gpt2.encode([w26.ASK_CAPITAL]))[:, 0]
    typed = gpt2.encode([w26.ASK_CAPITAL.replace(" x", " Cuba")])
    assert typed[0, prompt.place] == gpt2.token(" Cuba")
    states = gpt2.states(typed)
    found = prompt(states[:, 0, prompt.place])
    assert_close(found, gpt2.lens(states[:, -1, -1]), atol=2e-3, rtol=1e-4)


def test_no_donor_meets_its_question(gpt2):
    """Change one donor. Its own row of the question's list must stay the same."""
    donors = w26b.Donors(gpt2, "what comes next")
    asked = []

    def ask(states):
        asked.append(states.clone())
        return states

    changed = donors.states.clone()
    changed[0] += 5
    for states in (donors.states, changed):
        w26b.sum_without_meeting(ask, lambda states: states, states, donors.stranger())
    before, after = asked
    assert_close(after[0], before[0], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(after[1], before[1], atol=1e-2)
    assert (donors.right != donors.right[donors.stranger()]).all()


def test_the_repeating_prompt_gives_no_answer_away():
    shown = set(re.findall(r"\w+", w26b.REPEAT))
    for name in w26b.ASKED:
        answers, _ = w26.QUESTIONS[name]
        assert not shown & set(answers.values()), name


def test_gpt2_gives_the_numbers_of_the_first_exercise():
    first, second = core.saved("W26")["questions"], core.saved("W26b")["models"]["GPT-2"]
    for name, row in second.items():
        assert row["donors"] == first[name]["donors"]
        for ours, theirs in ((w26b.PATCHED, "Patchscope"), (w26b.LENS, "sum")):
            found = {key: row[ours][key] for key in first[name][theirs]}
            assert found == first[name][theirs]


def test_a_rerun_gives_the_saved_result(gpt2):
    again = core.readable(w26b.experiment(models=["GPT-2"], questions=["what comes next"]))
    saved = core.saved("W26b")["models"]["GPT-2"]["what comes next"]
    assert again["models"]["GPT-2"]["what comes next"] == saved


def test_a_score_can_allow_or_forbid_copying(gpt2):
    donors = w26b.Donors(gpt2, "opposite")
    scores = torch.zeros(len(donors.own), gpt2.lens(donors.states[:1]).shape[1])
    rows = torch.arange(len(donors.own))
    scores[rows, donors.right] = 1
    assert donors.score(scores)["rate"] == donors.score(scores)["copying allowed"] == 1
    scores[rows, donors.own] = 2  # now each donor's own word is the best
    assert donors.score(scores)["rate"] == 1
    assert donors.score(scores)["copying allowed"] == 0


def test_the_long_run_agrees_with_the_notebook():
    short, wide = core.saved("W26b"), core.saved("W26_models")
    for name, row in short["models"].items():
        assert wide[w26b.REPEAT]["models"][name] == row


# The guide


def guide() -> str:
    """The second exercise of W26, up to the bonus."""
    week = re.split(r"(?m)^## ", README)
    week = next(part for part in week if part.startswith("W26"))
    return week.split("### Second exercise")[1].split("### Bonus")[0]


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?=%| points)", text))


def test_guide_quotes_the_saved_result():
    result = core.saved("W26b")
    text, printed = guide(), w26b.summary(result)
    gpt, smol, qwen = result.values()

    def rate(row, question, method):
        return w26.percent(row[question][method])

    def behind(row, question):
        """How far the sum trails, as a positive number of points."""
        found = row[question]["sum minus Patchscope"]
        high, low = (f"{-100 * end:.0f}" for end in found["interval"])
        return f"{-100 * found['mean']:.0f} points [{low}, {high}]"

    def best_weight(row):
        weights = row["opposite"]["by weight"].values()
        return w26.percent(max(weights, key=lambda one: one["rate"]))

    def table(label, question, method):
        cells = " | ".join(rate(row, question, method) for row in result.values())
        return f"| {label} | {cells} |"

    patched, lens, apart = w26b.PATCHED, w26b.LENS, w26b.APART
    sums = "Sum, the logit lens reads", "Sum, the model reads"
    quotes = [
        w26b.REPEAT.removesuffix(" ->"),
        f"get {rate(smol, 'capital', patched)} and {rate(qwen, 'capital', patched)} of the capitals",
        f"The sum gets {rate(smol, 'capital', lens)} and {rate(qwen, 'capital', lens)}",
        ", ".join(smol["capital"][w26.SHOWN][lens]["best words"]),
        table("Capital: Patchscope", "capital", patched),
        table("Opposite: Patchscope", "opposite", patched),
        *(
            table(label, question, method)
            for question in ("capital", "opposite")
            for label, method in zip(sums, (lens, apart), strict=True)
        ),
        f"Languages get {rate(smol, 'language', apart)} and {rate(qwen, 'language', apart)}",
        f"by {behind(qwen, 'capital')} on Qwen2.5's capitals",
        f"GPT-2 gets {w26.percent(gpt['opposite']['by weight']['1.5'])} of the opposites",
        (
            f"it's {rate(gpt, 'opposite', 'one question list for all donors')} instead of "
            f"{rate(gpt, 'opposite', apart)}"
        ),
        f"{best_weight(smol)} against {rate(smol, 'opposite', patched)}",
        f"{best_weight(qwen)} against {rate(qwen, 'opposite', patched)}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    gaps = [
        -100 * row[question]["sum minus Patchscope"]["mean"]
        for row in (smol, qwen)
        for question in ("opposite", "what comes next")
    ]
    assert f"by at least {min(gaps):.0f} points in both newer models" in text
    strangers = [one[w26b.STRANGER]["rate"] for row in result.values() for one in row.values()]
    assert f"no sum gets more than {100 * max(strangers):.0f}%" in text
    known = set(re.findall(r"\d+", printed)) | {f"{gap:.0f}" for gap in gaps}
    before_the_mistake = text.split("If you give `ask` the donor itself")[0]
    numbers = set(re.findall(r"\d+(?=%| points)", before_the_mistake))
    assert not [number for number in numbers if number not in known]


def test_the_mistake_does_what_the_guide_says(gpt2):
    result = w26b.experiment(sum_without_meeting=broken(), models=["GPT-2"], questions=["opposite"])
    row, text = result["GPT-2"]["opposite"], guide().split("If you give `ask` the donor itself")[1]
    assert w26.percent(row[w26b.APART]) in text
    assert w26.percent(row[w26b.STRANGER]) in text
    assert w26b.draw(core.readable(result)).axes


def test_the_figure_draws():
    assert w26b.draw(core.saved("W26b")).axes
