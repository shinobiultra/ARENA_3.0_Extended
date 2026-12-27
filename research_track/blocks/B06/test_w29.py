"""Compare the reader with stock GPT-2, then W29's check, its figure and its saved result."""

import random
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
    namespace = {}
    exec(dedent(w29.BROKEN), namespace)  # noqa: S102
    return namespace["broken_swap_test"]


# The exercise


def swapped_by(pick):
    """A swap test that takes each new word from `pick(all sentences, index, slot)`."""

    def test(ask, sentences, slot):
        new = [{**s, slot: pick(sentences, i, slot)} for i, s in enumerate(sentences)]
        pairs = list(zip(ask(sentences), ask(new), strict=True))
        return sum(a != b for a, b in pairs) / len(pairs)

    return test


def at_random(sentences, index, slot):
    return random.choice([s[slot] for s in sentences if s[slot] != sentences[index][slot]])


def next_one(sentences, index, slot):
    return sentences[(index + 1) % len(sentences)][slot]


def in_one_call(ask, sentences, slot):
    new = [{**s, slot: at_random(sentences, i, slot)} for i, s in enumerate(sentences)]
    words = ask(sentences + new)
    half = len(sentences)
    return (
        torch.tensor([a != b for a, b in zip(words[:half], words[half:], strict=True)])
        .float()
        .mean()
    )


@pytest.mark.parametrize("answer", [w29.swap_test, swapped_by(at_random), in_one_call])
def test_check_accepts_correct_answers(answer):
    w29.check(answer)


def changes_its_input(ask, sentences, slot):
    before = ask(sentences)
    for index, sentence in enumerate(sentences):
        sentence[slot] = at_random(sentences, index, slot)
    return sum(a != b for a, b in zip(before, ask(sentences), strict=True)) / len(before)


def takes_the_whole_sentence(ask, sentences, slot):
    new = [{**s, **sentences[i - 1]} for i, s in enumerate(sentences)]
    return sum(a != b for a, b in zip(ask(sentences), ask(new), strict=True)) / len(new)


def forgets_the_rest(ask, sentences, slot):
    ask([{slot: at_random(sentences, i, slot)} for i in range(len(sentences))])


def looks_for_the_new_word(ask, sentences, slot):
    new = [{**s, slot: at_random(sentences, i, slot)} for i, s in enumerate(sentences)]
    return sum(a == s[slot] for a, s in zip(ask(new), new, strict=True)) / len(new)


def overwrites_the_verb(ask, sentences, slot):
    return w29.swap_test(ask, [{**one, "verb": "left"} for one in sentences], slot)


def looks_at_one_sentence_for(which):
    """Right for the other slots. For this one, the first sentence stands for all of them."""

    def test(ask, sentences, slot):
        if slot != which:
            return w29.swap_test(ask, sentences, slot)
        new = [{**s, slot: next_other(sentences, i, slot)} for i, s in enumerate(sentences)]
        return float(ask(sentences)[0] != ask(new)[0])

    return test


def next_other(sentences, index, slot):
    others = sentences[index + 1 :] + sentences[:index]
    return next(one[slot] for one in others if one[slot] != sentences[index][slot])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "changed too"),
        (overwrites_the_verb, "Change only the person"),
        *((looks_at_one_sentence_for(slot), "of 5 answers") for slot in vr.KINDS),
        (looks_for_the_new_word, "not with the new word"),
        (takes_the_whole_sentence, "changed too"),
        (swapped_by(next_one), "kept their own person"),
        (swapped_by(lambda *x: "Zoe"), "from one of the other sentences"),
        (changes_its_input, "changed the sentences it was given"),
        (forgets_the_rest, "needs all words"),
        (lambda *x: 1 - w29.swap_test(*x), "stay the same"),
        (lambda *x: [w29.swap_test(*x)], "one number"),
        (lambda *x: 100 * w29.swap_test(*x), "between 0 and 1"),
        (lambda *x: float(w29.swap_test(*x) > 0), "2 of 5 answers"),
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
    """Write each translated donor into a full run of GPT-2 and compare the next-word scores."""
    donors = vr.collect(vr.write(vr.FULL, vr.draw_facts(4, seed=5)))
    questions = list(vr.QUESTIONS.values())
    reader, prompts = vr.Reader(donors), vr.Prompts(questions)
    with torch.no_grad():
        assert_close(reader.scores(prompts, donors)[:, 0], prompts.scores, atol=2e-3, rtol=1e-4)
        reader.matrix += torch.randn(768, 768, generator=torch.Generator().manual_seed(0)) / 9
        found = reader.scores(prompts, donors)
        moved = [reader.matrix.T @ ((d - reader.mean) / reader.scale) + reader.bias for d in donors]
        start = prompts.last[:, None] + torch.stack(moved)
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


def test_a_margin_is_the_lead_over_the_best_other_word(model, monkeypatch):
    """Work it out from the probabilities, before and after a swap of the place."""
    facts = vr.draw_facts(12, seed=9, part="test")
    reader = vr.Reader(vr.collect(vr.write(vr.FULL, facts)))
    reader.matrix = torch.eye(core.WIDTH)
    monkeypatch.setattr(w29, "TESTED", 12)
    monkeypatch.setattr(w29, "SWAPS", [("place last", "place")])
    study = w29.Study(reader)
    assert study.facts == facts
    new = w29.swapped(facts, "place")
    assert all(a["place"] != b["place"] for a, b in zip(facts, new, strict=True))
    with torch.no_grad():
        before, after = (
            reader.scores(study.prompts, vr.collect(vr.write(vr.FULL, asked)))[w29.WHERE]
            for asked in (facts, new)
        )
    words = before.argmax(-1).tolist()
    found = study.margins()["place last"]["place"]
    for name, scores in (("before", before), ("after", after)):
        leads = []
        for row, word in zip(scores.softmax(-1), words, strict=True):
            others = torch.cat([row[:word], row[word + 1 :]])
            leads.append((row[word] / others.max()).log())
        expected = torch.stack(leads).quantile(0.5).exp().item()
        assert found[name] == pytest.approx(expected, rel=2e-3)


def test_no_sentence_before_or_after_a_swap_was_trained_on():
    """Every word that any swap could bring in must leave the sentence new to the reader."""
    facts = vr.draw_facts(w29.TESTED, seed=9, part="test")
    trained = set(vr.write(vr.FULL, vr.draw_facts(w29.SENTENCES, seed=100)))
    probed = set(vr.write(vr.PLACE_FIRST, vr.draw_facts(1000, seed=101)))
    asked = list(facts)
    for kind in vr.KINDS:
        groups = vr.groups(facts, kind)
        assert sorted(map(str, facts)) == sorted(str(fact) for group in groups for fact in group)
        for group in groups:
            choices = {fact[kind] for fact in group}
            assert len(choices) > 1
            asked += [{**fact, kind: word} for fact in group for word in choices]
    assert {vr.part_of(fact) for fact in asked} == {"test"}
    assert not trained & set(vr.write(vr.FULL, asked))
    assert not probed & set(vr.write(vr.PLACE_FIRST, asked))
    examples = core.saved("W29")["examples"]
    texts = {f" {text.replace('X', thing)}" for text in examples for thing in w29.EXAMPLE_THINGS}
    assert not (trained | probed) & texts


def test_percent_rounds_only_exact_rates_to_all_or_nothing():
    rates = (0, 0.005, 0.01, 0.5, 0.99, 0.995, 1)
    assert [w29.percent(x) for x in rates] == ["0%", "<1%", "1%", "50%", "99%", ">99%", "100%"]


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
    probe = result["linear probe, place first"]
    people, things, places = (right[kind] for kind in vr.KINDS)
    extra = result["extra words"][0]
    endings = {f" {name}": row["names the right place"] for name, row in extra.items()}
    endings[""] = first["where"]["place last"]["names the right place"]
    examples = dict(result["examples"])
    drink, _, sword = examples.pop("Emma left the X in the office by accident.")
    examples.pop("Emma left the X in the office today.")
    swapped, same = where["no place"]["thing"], result["always the same place"]
    new = moved["names the new place after a swap"]
    assert w29.TESTED - new["n"] == 2
    assert percent(same["rate"]) == percent(moved["names the right place"]["rate"])
    thing, person = (percent(where["place last"][kind]["rate"]) for kind in ("thing", "person"))
    instead = f"instead of {thing} and {person}"
    quotes = [
        f"{people} of the people, {things} of the things and {places} of the places",
        f"changes it for {round(swapped['rate'] * swapped['n'])} of {swapped['n']} sentences",
        f"for {percent(where['place first']['thing']['rate'])} of those with the place in front",
        f"names the thing itself in {percent(empty['names the thing']['rate'])} of the sentences",
        f"in another {percent(empty['names some place']['rate'])} a place",
        f"names the right place in only {percent(moved['names the right place']['rate'])} of the",
        f"Always saying *{same['word']}* would score just as well",
        f"Another place does change {percent(where['place first']['place']['rate'])} of these",
        f"in only {round(new['rate'] * new['n'])} of {new['n']} cases to the new place",
        f"Even another person changes {percent(where['place first']['person']['rate'])}",
        f"finds the place in {round(probe['rate'] * probe['n'])} of {probe['n']}",
        *(f"| *{text}* | {' | '.join(row)} |" for text, row in examples.items()),
        f"by accident.*, it says *{drink}*. With a sword instead of the drink, it says *{sword}*",
        *(f"| *in the office{name}.* | {percent(row['rate'])} |" for name, row in endings.items()),
        instead,
    ]
    assert not [quote for quote in quotes if quote not in text]
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]
    # What the guide says in words, for both readers.
    for words in result["extra words"]:
        assert words["by accident"]["no place, says most often"]["word"] == "hospital"
        assert max(row["names the right place"]["rate"] for row in words.values()) < 0.5
    for reader, lead in zip(result["readers"], result["leads"], strict=True):
        last = reader["where"]["place last"]
        swaps = last["changes after another"]
        assert swaps["place"]["rate"] == 1
        assert last["names the new place after a swap"]["rate"] > 0.98
        assert max(swaps["thing"]["rate"], swaps["person"]["rate"]) < 0.03
        for row in lead["rows"].values():
            assert row["right"] > 0.97
            assert max(row["says W"], row["says W, no place"]) < 0.03
    assert first["where"]["place last"]["names the new place after a swap"]["rate"] == 1
    for found in result["times as likely as its best rival"]:
        last = found["place last"]
        assert 550 < last["thing"]["before"] < 650
        assert min(last[kind]["after"] / last[kind]["before"] for kind in ("thing", "person")) > 1
    sure = result["times as likely as its best rival"][0]
    empty, front = (sure[name]["thing"]["before"] for name in ("no place", "place first"))
    assert f"it's only {empty:.0f} and {front:.0f} times as likely" in text
    controls = result["controls"]
    assert controls["first word's vector"] == controls["without the matrix"] == 0
    assert controls["question alone"][w29.WHERE] == "early"


def test_the_figure_draws():
    assert w29.draw(core.saved("W29")).axes
