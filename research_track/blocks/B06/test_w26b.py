"""Check W26's second exercise against wrong answers, W26 itself and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w26, w26_models, w26b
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


def test_question_average_omits_its_own_donor(gpt2):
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


def test_all_question_inputs_together_identify_the_omitted_donors():
    donors = torch.tensor([[2.0], [4.0], [6.0], [8.0]])
    # Pass the question input straight through and silence the repeating prompt.
    inputs, _ = w26b.sum_without_meeting(
        lambda x: x, torch.zeros_like, donors, torch.tensor([1, 2, 3, 0])
    )
    recovered = inputs.sum(0) - (len(inputs) - 1) * inputs
    assert_close(recovered, donors)


def test_centered_donor_can_solve_both_cases_even_when_raw_and_stranger_fail():
    # The same distractor wins both raw lists. Subtraction removes it entirely.
    scores = torch.tensor([[3.0, 0.0, 9.0], [0.0, 3.0, 9.0]])
    summed, stranger = w26b.sum_without_meeting(
        torch.zeros_like, lambda x: x, scores, torch.tensor([1, 0])
    )
    centered = scores - scores.flip(0)
    assert_close(summed, centered)
    assert scores.argmax(1).tolist() == [2, 2]
    assert summed.argmax(1).tolist() == [0, 1]
    assert stranger.argmax(1).tolist() == [1, 0]


def test_the_subtracted_list_is_what_the_sum_adds_to_the_question(gpt2):
    """Without a question the sum is the donor's list alone, so both rows must agree."""
    read = w26b.prompt_of("GPT-2", w26b.REPEAT)

    def no_question(ask, repeat, donors, stranger):
        return w26b.sum_without_meeting(
            lambda states: torch.zeros_like(repeat(states)), repeat, donors, stranger
        )

    row = w26b.one_question(gpt2, "opposite", read, no_question)
    assert row[w26b.APART] == row[w26b.SUBTRACTED]
    assert row[w26b.QUESTION_ADDS]["mean"] == 0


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


def test_capital_comparison_uses_the_same_unrestricted_vocabulary_in_both_rows():
    capital = core.saved("W26b")["models"]["SmolLM2"]["capital"]
    n = capital["donors"]

    def hits(method, key="rate"):
        return round(n * capital[method][key])

    text = guide()
    assert f"from {hits(w26b.LENS)} to {hits(w26b.APART)} of {n} capitals" in text
    matched, swapped = (hits(method, "copying allowed") for method in (w26b.APART, w26b.STRANGER))
    assert f"{matched} of {n} against {swapped}" in text
    alone = hits(w26b.SUBTRACTED, "copying allowed")
    assert f"it gets {alone} of {n}, and the sum gets {matched}" in text
    assert capital[w26b.QUESTION_ADDS]["interval"][0] > 0, "Yes, we needed both lists."
    best = capital[w26.SHOWN][w26b.APART]  # the same subtracted list
    assert best.index("Havana") == 3 and f"it starts with *{', '.join(best[:4])}*" in text
    closing = README.split("### Looking back")[1]
    assert f"the sum's {matched} of {n} were matched by a stranger's list ({swapped})" in closing
    assert f"the donor's list alone ({alone} after subtraction)" in closing


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W26b")["models"], guide()
    gpt, smol = result["GPT-2"], result["SmolLM2"]
    patched, lens, apart = w26b.PATCHED, w26b.LENS, w26b.APART

    def rate(row, question, method):
        return w26.percent(row[question][method])

    def behind(row, question):
        """How far the sum trails, as a positive number of points."""
        found = row[question]["sum minus Patchscope"]
        high, low = (f"{-100 * end:.0f}" for end in found["interval"])
        return f"{-100 * found['mean']:.0f} points [{low}, {high}]"

    def of(row, question, key):
        word, count, total = row[question][key]
        return word, f"{count} of {total}"

    wrong = {name: of(row, "opposite", w26b.WRONG) for name, row in result.items()}
    favorite = {name: of(row, "opposite", w26b.FAVORITE) for name, row in result.items()}

    def drop(row, method):
        """From the score without copying to the score with it, on opposites."""
        found = row["opposite"][method]
        return f"from {w26.percent(found)} to {100 * found['copying allowed']:.0f}%"

    differently = smol["language"][w26b.SPELLING]["differently"]
    like = smol["language"][w26b.SPELLING]["like the country"]
    assert like[apart] == like[patched] == like["donors"], (
        "The whole gap is in the other languages."
    )
    late = smol["what comes next"]
    assert late[w26b.WRONG][0] == late[w26b.RUNNER_UP][0] != late[w26b.FAVORITE][0]
    quotes = [
        w26b.REPEAT.removesuffix(" ->"),
        f"gets {rate(smol, 'capital', patched)} of the capitals",
        f"the sum gets {rate(smol, 'capital', lens)}",
        ", ".join(smol["capital"][w26.SHOWN][lens]),
        f"trail by {behind(smol, 'language')}",
        f"*{wrong['GPT-2'][0]}* in GPT-2, *{wrong['SmolLM2'][0]}* in SmolLM2",
        "SmolLM2's *{}* is the list's second choice after *{}*".format(
            smol["what comes next"][w26b.WRONG][0], smol["what comes next"][w26b.FAVORITE][0]
        ),
        f"like the country: {differently[apart]} of {differently['donors']}, against {differently[patched]}",
        "That word is {} of GPT-2's {} mistakes".format(*wrong["GPT-2"][1].split(" of ")),
        "{} of SmolLM2's {}".format(*wrong["SmolLM2"][1].split(" of ")),
        f"GPT-2's sum falls {drop(gpt, apart)}, SmolLM2's {drop(smol, apart)}",
        f"and GPT-2's Patchscope {drop(gpt, patched)}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    lost = [
        one["rate"] - one["copying allowed"]
        for one in (gpt["capital"][apart], smol["capital"][apart])
    ]
    assert f"loses at most {100 * max(lost):.0f} points" in text
    for name, row in result.items():
        assert favorite[name] == (wrong[name][0], f"{row['opposite']['donors']} of 36")
        strangers = [one[w26b.STRANGER] for one in row.values()]
        assert max(one["rate"] for one in strangers) == 0, "The sum gets nothing right."
        gap = row["capital"]["sum minus Patchscope"]["mean"]
        assert abs(gap) < 0.12, "The capitals come back."


def test_guide_quotes_the_other_prompt():
    models, text = core.saved("W26_models")[w26_models.OR]["models"], guide()

    def rates(question, method):
        return [w26.percent(row[question][method]) for row in models.values()]

    gpt, smol, qwen = rates("opposite", w26b.ALONE)
    assert gpt == smol
    assert f"{gpt} in GPT-2 and SmolLM2, and {qwen} in Qwen2.5" in text
    assert "comes next, too: {}, {} and {}".format(*rates("what comes next", w26b.ALONE)) in text
    capitals = rates("capital", w26b.APART)
    assert f"it finds {capitals[0]} in GPT-2 and {capitals[1]} in SmolLM2" in text


def test_the_other_prompt_runs_in_the_notebook(gpt2):
    again = w26b.experiment(models=["GPT-2"], questions=["opposite"], donor_prompt=w26_models.OR)
    saved = core.saved("W26_models")[w26_models.OR]["models"]["GPT-2"]["opposite"]
    assert core.readable(again)["models"]["GPT-2"]["opposite"] == saved


def test_most_wrong_languages_are_the_countrys_own_adjective():
    own = {
        "Iran": "Iranian",
        "Iraq": "Iraqi",
        "Syria": "Syrian",
        "Egypt": "Egyptian",
        "Austria": "Austrian",
        "Lebanon": "Lebanese",
        "Cuba": "Cuban",
        "Chile": "Chilean",
    }
    row = core.saved("W26b")["models"]["SmolLM2"]["language"]
    missed = row[w26b.MISSED]
    assert set(missed) <= set(own), "Add the new country's adjective."
    assert len(missed) == row[w26b.WRONG][2] == 8
    assert sum(own[country] == word for country, word in missed.items()) == 6
    assert missed["Iraq"] == "Iraqi"
    assert "Six of its eight mistakes are the country's own adjective" in guide()


def test_the_mistake_does_what_the_guide_says():
    name = "SmolLM2"
    try:
        result = w26b.experiment(broken(), models=[name], questions=["opposite"])
    except OSError:
        pytest.skip(f"{name} is not in the local cache")
    row, text = result["models"][name]["opposite"], guide().split("**Break it.**")[1]
    assert f"{name}'s sum gets {w26.percent(row[w26b.APART])}" in text
    assert f"still gets {w26.percent(row[w26b.STRANGER])}" in text
    assert w26b.draw(core.readable(result)).axes


def test_the_figures_draw():
    assert w26b.draw(core.saved("W26b")).axes
    assert w26_models.draw(core.saved("W26_models")).axes
