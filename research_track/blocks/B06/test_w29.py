"""Compare the reader with stock GPT-2, then W29's check, its figure and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import vector_reader as vr
from . import w29

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w29.BROKEN), namespace)  # noqa: S102
    return namespace["broken_cross"]


# The exercise


def one_pair_at_a_time(questions, donors, mean, scale, matrix, bias):
    rows = [[q + matrix.T @ ((d - mean) / scale) + bias for d in donors] for q in questions]
    return torch.stack([torch.stack(row) for row in rows])


def with_einsum(questions, donors, mean, scale, matrix, bias):
    moved = torch.einsum("de,ef->df", (donors - mean) / scale, matrix) + bias
    return questions.unsqueeze(1) + moved.unsqueeze(0)


@pytest.mark.parametrize("answer", [w29.cross, one_pair_at_a_time, with_einsum])
def test_check_accepts_correct_answers(answer):
    w29.check(answer)


def moved(donors, mean, scale, matrix, bias):
    return (donors - mean) / scale @ matrix + bias


def changes_its_input(questions, donors, *rest):
    answer = w29.cross(questions, donors, *rest)
    donors -= 1
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "question is gone"),
        (lambda q, d, m, s, a, b: q[:, None] + d / s @ a + b, "Subtract the mean"),
        (lambda q, d, m, s, a, b: q[:, None] + (d - m) @ a + b, "Divide by the scale"),
        (lambda q, d, m, s, a, b: q[:, None] + (d - m) / s @ a, "bias is missing"),
        (lambda q, d, m, s, a, b: q[:, None] + moved(d, m, s, a.T, b), "on the right"),
        (lambda q, d, *rest: q + moved(d, *rest)[:, None], "question, donor, width"),
        (lambda q, d, *rest: w29.cross(q, d, *rest).detach(), "Keep the matrix attached"),
        (changes_its_input, "changed `donors`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w29.check(mistake)


# The reader


def test_every_word_is_one_token(model):
    for word in (*vr.PEOPLE, *vr.THINGS, *vr.PLACES, *w29.SUGGESTIONS, vr.UNKNOWN):
        core.token(f" {word}")


def test_donors_match_stock_gpt2(model):
    facts = vr.draw_facts(3, seed=5)
    for template in w29.SENTENCE_KINDS.values():
        texts = vr.write(template, facts)
        kept = model(core.encode(texts), output_hidden_states=True).hidden_states
        assert_close(vr.collect(texts), kept[vr.READ_AFTER][:, -1], atol=1e-3, rtol=1e-4)


def test_the_reader_matches_a_patched_stock_gpt2(model):
    """Write the crossed state into a full run of GPT-2 and compare the next-word scores."""
    donors = vr.collect(vr.write(vr.FULL, vr.draw_facts(4, seed=5)))
    questions = list(vr.QUESTIONS.values())
    reader, prompts = vr.Reader(w29.cross, donors), vr.Prompts(questions)
    with torch.no_grad():
        assert_close(reader.scores(prompts, donors)[:, 0], prompts.scores, atol=2e-3, rtol=1e-4)
        reader.matrix += torch.randn(768, 768, generator=torch.Generator().manual_seed(0)) / 9
        found = reader.scores(prompts, donors)
    inputs = (prompts.last, donors, reader.mean, reader.scale, reader.matrix, reader.bias)
    start = w29.cross(*inputs).detach()
    for i, question in enumerate(questions):

        def patch(block, args, kwargs, row=start[i]):
            resid = args[0].clone()
            resid[:, -1] = row
            return (resid, *args[1:]), kwargs

        block = model.transformer.h[vr.WRITE_BEFORE]
        hook = block.register_forward_pre_hook(patch, with_kwargs=True)
        try:
            expected = model(core.encode([question]).expand(4, -1)).logits[:, -1]
        finally:
            hook.remove()
        assert_close(found[i], expected, atol=5e-3, rtol=1e-4)


def test_a_swap_changes_one_word_and_no_test_sentence_was_trained_on():
    facts = vr.draw_facts(w29.TESTED, seed=9, part="test")
    for kind in vr.KINDS:
        for before, after in zip(facts, vr.swap(facts, kind, seed=1), strict=True):
            assert [name for name in before if before[name] != after[name]] == [kind]
    trained = set(vr.write(vr.FULL, vr.draw_facts(w29.SENTENCES, seed=100)))
    assert not trained & set(vr.write(vr.FULL, facts))


# The guide


def guide() -> str:
    """The W29 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W29"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W29")
    text, printed = guide(), w29.summary(result)
    first, percent = result["readers"][0], w29.percent
    where = {name: row["changes after another"] for name, row in first["where"].items()}
    right = {kind: percent(row["rate"]) for kind, row in first["right"].items()}
    empty, moved = first["where"]["no place"], first["where"]["place first"]
    quotes = [
        f"{right['person']} of the people, {right['thing']} of the things and {right['place']} of the places",
        f"changes {percent(where['no place']['thing']['rate'])} of the time",
        f"For {percent(empty['names the thing']['rate'])} of the sentences",
        f"another {percent(empty['names some place']['rate'])}",
        f"for only {percent(moved['names the right place']['rate'])} of them",
        f"still changes the answer {percent(where['place first']['thing']['rate'])} of the time",
        f"finds the place in {percent(result['linear probe, place first'])}",
        *(f"| *{text}* | {' | '.join(row)} |" for text, row in result["examples"].items()),
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    # What the guide says in words, for both readers.
    for reader, lead in zip(result["readers"], result["leads"], strict=True):
        swaps = reader["where"]["place last"]["changes after another"]
        assert swaps["place"]["rate"] == 1
        assert max(swaps["thing"]["rate"], swaps["person"]["rate"]) < 0.03
        for row in lead["rows"].values():
            assert row["right"] > 0.97
            assert max(row["says W"], row["says W, no place"]) < 0.03
    controls = result["controls"]
    assert controls["first word's vector"] == controls["without the matrix"] == 0
    assert controls["question alone"][w29.WHERE] == "early"


def test_the_figure_draws():
    assert w29.draw(core.saved("W29")).axes
