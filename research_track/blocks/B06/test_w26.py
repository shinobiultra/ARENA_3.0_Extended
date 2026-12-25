"""Compare W26 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w26

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {}
    exec(dedent(w26.BROKEN), namespace)  # noqa: S102
    return namespace["broken_without_patching"]


# The exercise


def one_donor_at_a_time(receiver_scores, donor_scores):
    rows = []
    for i, (receiver, donor) in enumerate(zip(receiver_scores, donor_scores, strict=True)):
        others = torch.cat([donor_scores[:i], donor_scores[i + 1 :]])
        rows.append(receiver + donor - others.mean(0))
    return torch.stack(rows)


def rescaled_in_double_precision(receiver_scores, donor_scores):
    donors, count = donor_scores.double(), len(donor_scores)
    return receiver_scores + (donors - donors.mean(0)) * count / (count - 1)


@pytest.mark.parametrize(
    "answer", [w26.without_patching, one_donor_at_a_time, rescaled_in_double_precision]
)
def test_check_accepts_correct_answers(answer):
    w26.check(answer)


def assumes_five_donors(receiver_scores, donor_scores):
    return receiver_scores + donor_scores - (donor_scores.sum(0) - donor_scores) / 4


def changes_its_input(receiver_scores, donor_scores):
    answer = w26.without_patching(receiver_scores, donor_scores)
    receiver_scores += 1
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "other donors score"),
        (lambda r, d: r + d - d.mean(0), "own average"),
        (lambda r, d: r + d - d.mean(1, keepdim=True), "vocabulary"),
        (lambda r, d: r + d + w26.others_average(d), "not add"),
        (lambda r, d: r - w26.others_average(d), "missing"),
        (lambda r, d: d - w26.others_average(d), "receiver's row"),
        (lambda r, d: (r + d).mean(0), "one row"),
        (changes_its_input, "changed `receiver_scores`"),
        (assumes_five_donors, "others' average"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w26.check(mistake)


# The experiment


def test_the_patchscope_matches_stock_gpt2(model):
    asked = w26.Question("what comes next")
    tokens = core.encode([w26.QUESTIONS["what comes next"][1]]).expand(3, -1)
    words = [f" {word}" for word in list(asked.answers)[:3]]
    kept = model(core.encode(words), output_hidden_states=True).hidden_states
    donors = kept[w26.READ_AFTER][:, -1]
    assert_close(asked.donors[:3], donors, atol=1e-3, rtol=1e-4)

    def patch(block, args, kwargs):
        resid = args[0].clone()
        resid[:, asked.receiver.position] = donors
        return (resid, *args[1:]), kwargs

    hook = model.transformer.h[w26.PATCH_BEFORE].register_forward_pre_hook(patch, with_kwargs=True)
    try:
        expected = model(tokens).logits[:, -1]
    finally:
        hook.remove()
    assert_close(asked.patched[:3], expected, atol=2e-3, rtol=1e-4)


def test_no_donor_meets_the_question(model):
    """Changing one donor must leave its own row of the receiver's scores alone."""
    asked = w26.Question("what comes next")
    changed = asked.donors.clone()
    changed[0] += 5
    average = w26.others_average(changed)
    assert_close(average[0], asked.average[0], atol=1e-4, rtol=1e-4)
    assert not torch.allclose(average[1], asked.average[1], atol=1e-2)
    assert (asked.words(asked.patched) != asked.own).all()
    assert (asked.right != asked.right.roll(asked.shift())).all()


def test_no_prompt_gives_an_answer_away():
    for name, (answers, prompt) in w26.QUESTIONS.items():
        shown = set(re.findall(r"\w+", prompt))
        assert not [word for word in answers if {word, answers[word]} <= shown], name


# The guide


def guide() -> str:
    """The W26 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W26"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W26")
    text, printed = guide(), w26.summary(result)
    questions = result["questions"]
    capital, longer = questions["capital"], questions["capital, longer names"]

    def rate(name, method):
        return w26.percent(questions[name][method])

    def gap(name):
        row = questions[name]["sum minus Patchscope"]
        low, high = map(w26.points, row["interval"])
        return f"{w26.points(row['mean'])} points [{low}, {high}]".replace("-", "\N{MINUS SIGN}")

    cuba = result["Cuba"]
    places = {name: row["place of Havana"] for name, row in cuba.items()}
    alone = {
        side: max((row[side] for row in questions.values()), key=lambda row: row["rate"])
        for side in ("receiver alone", "donor alone", "donor minus the others")
    }
    spelling = questions["language"]["sum, by spelling"]
    alike, different = spelling["starts like the country"], spelling["starts differently"]
    echo = questions["opposite"]["repeats the donor if allowed"]["sum"]
    same = f"{100 * capital['same word from both']:.0f}%"
    answers_only = "donor list, only the answers compete"
    early, best = "sum, donor read before any block", "sum, donor read after its best depth"
    early_answers = "donor read before any block, only the answers compete"
    first = {name: rate("capital, longer names", name) for name in ("Patchscope", "sum")}
    quotes = [
        f"the Patchscope gets {rate('capital', 'Patchscope')} of the capitals",
        f"{rate('language', 'Patchscope')} of the languages",
        f"{rate('opposite', 'Patchscope')} of the opposites",
        f"{rate('what comes next', 'Patchscope')} of what comes next",
        f"capitals ({rate('capital', 'sum')}) and languages ({rate('language', 'sum')})",
        f"{gap('capital')} and {gap('language')}",
        f"On opposites it falls to {rate('opposite', 'sum')}",
        f"on what comes next to {rate('what comes next', 'sum')}",
        f"right for at most {w26.percent(alone['receiver alone'])} of the donors",
        f"the donor's for at most {w26.percent(alone['donor minus the others'])}, even after",
        f"still gets {rate('capital', early)} of the capitals",
        f"and {rate('language', early)} of the languages",
        f"gets the sum to {rate('opposite', best)}",
        f"{alike[0]} of the {alike[1]} languages",
        f"{different[0]} of the other {different[1]}",
        f"place {places['receiver']} of one list and place {places['donor minus the others']}",
        f"right one for {rate('capital', answers_only)}",
        f"picks the right one for {rate('capital', early_answers)}",
        f"do so for {w26.percent(echo)} of these words",
        f"Patchscope drops to {rate('capital, other words', 'Patchscope')}",
        f"it gets {rate('capital, as a list', 'Patchscope')}",
        f"The sum stays at {rate('capital, other words', 'sum')} both times",
        f"On {longer['donors']} countries",
        f"gets {first['Patchscope']} and the sum {first['sum']}, a gap of −10 points [−21, 0]",
        f"only {same} of the {capital['donors']} countries",
        *(", ".join(cuba[name]["best words"]) for name in list(cuba)[:3]),
    ]
    assert not [quote for quote in quotes if quote not in text]
    before_the_mistake = text.split("**Break it.**")[0]
    numbers = set(re.findall(r"\d+(?=%| points)", before_the_mistake))
    assert not [number for number in numbers if number not in printed]
    assert alone["donor alone"]["rate"] <= alone["donor minus the others"]["rate"]
    assert gap("capital, longer names") == "−10 points [−21, +0]"
    wrong_lists = [row["sum with another donor's list"]["rate"] for row in questions.values()]
    assert rate("capital, as a list", "sum") == rate("capital, other words", "sum")
    assert max(wrong_lists) == 0, "The guide says that this control gets nothing right."
    assert places["your sum"] == 1


@pytest.mark.parametrize(
    ("question", "donor", "patched", "added"),
    [
        ("capital", "Germany", "Berlin", "Munich"),
        ("capital", "Syria", "Aleppo", "Damascus"),
        ("opposite", "rich", "poor", "richer"),
    ],
)
def test_guide_examples_match_the_saved_result(question, donor, patched, added):
    words = core.saved("W26")["questions"][question]["words (Patchscope, sum)"][donor]
    assert words == [patched, added]


def test_the_mistake_does_what_the_guide_says(model):
    result = w26.experiment(without_patching=broken(), questions=("capital",))
    answers = [
        added for _, added in result["questions"]["capital"]["words (Patchscope, sum)"].values()
    ]
    text = guide()
    assert f"to {w26.percent(result['questions']['capital']['sum'])}" in text
    assert f"*L*, for {answers.count('L')} of the {len(answers)} countries" in text
    assert w26.draw(core.readable(result)).axes
