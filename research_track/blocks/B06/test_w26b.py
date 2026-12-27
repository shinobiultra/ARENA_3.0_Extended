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


def test_guide_quotes_the_saved_result():
    wide = core.saved("W26_models")
    result, others = core.saved("W26b")["models"], wide[w26b.REPEAT]["models"]
    text = guide()
    gpt, smol, qwen = result["GPT-2"], result["SmolLM2"], others["Qwen2.5"]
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
    quotes = [
        w26b.REPEAT.removesuffix(" ->"),
        f"gets {rate(smol, 'capital', patched)} of the capitals",
        f"the sum gets {rate(smol, 'capital', lens)}",
        ", ".join(smol["capital"][w26.SHOWN][lens]),
        f"trail by {behind(smol, 'language')}",
        f"*{wrong['GPT-2'][0]}* in GPT-2, *{wrong['SmolLM2'][0]}* in SmolLM2",
        "That word is {} of GPT-2's {} mistakes".format(*wrong["GPT-2"][1].split(" of ")),
        "{} of SmolLM2's {}".format(*wrong["SmolLM2"][1].split(" of ")),
        "from {} of the capitals to {:.0f}%".format(
            rate(qwen, "capital", apart), 100 * qwen["capital"][apart]["copying allowed"]
        ),
        f"stays at {rate(qwen, 'capital', patched)}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    word, count, donors = gpt["capital"][w26b.FAVORITE]
    assert (word, count) == ("Budapest", donors)
    copied = qwen["capital"][patched]["copying allowed"]
    assert copied == qwen["capital"][patched]["rate"], "The guide says that it stays."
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
    assert "it gets *worse*: {}, {} and {}".format(*rates("opposite", w26b.APART)) in text
    assert f"only {rates('capital', w26b.APART)[0]} of GPT-2's capitals" in text


def test_the_other_prompt_runs_in_the_notebook(gpt2):
    again = w26b.experiment(models=["GPT-2"], questions=["opposite"], donor_prompt=w26_models.OR)
    saved = core.saved("W26_models")[w26_models.OR]["models"]["GPT-2"]["opposite"]
    assert core.readable(again)["models"]["GPT-2"]["opposite"] == saved


@torch.no_grad()
def test_the_wrong_language_in_the_guide_is_what_the_model_says():
    """No saved result holds this word, so ask the model again."""
    try:
        model = decoders.load("SmolLM2")
    except OSError:
        pytest.skip("SmolLM2 is not in the local cache")
    donors = w26b.Donors(model, "language")
    ask, repeat = (w26b.prompt_of(model.name, text) for text in (donors.text, w26b.REPEAT))
    summed = w26b.sum_without_meeting(ask, repeat, donors.states.clone(), donors.stranger())[0]
    said = model.words(donors.words(summed, donors.own))[list(donors.answers).index("Iraq")]
    assert said.strip() == "Iraqi"
    assert f"it says *{said.strip()}* for *Iraq*" in guide()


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
