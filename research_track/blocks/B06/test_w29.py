"""Compare the reader with stock GPT-2, then W29's check, its figure and its saved result."""

import random
import re
from copy import deepcopy
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import vector_reader as vr
from . import w29, w29b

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


def drops_repeated_questions(ask, sentences, slot):
    def deduplicated(rows):
        distinct = list({frozenset(row.items()): row for row in rows}.values())
        answers = ask(distinct)
        return [answers[distinct.index(row)] for row in rows]

    return in_one_call(deduplicated, sentences, slot)


def test_the_check_accepts_interleaved_batches():
    def interleaved(ask, sentences, slot):
        pairs = zip(sentences, w29.swapped(sentences, slot), strict=True)
        return sum(a != b for a, b in (ask([new, old]) for old, new in pairs)) / len(sentences)

    w29.check(interleaved)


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
        (drops_repeated_questions, "even when a swap recreates"),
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


class PlaceStudy(w29.Study):
    """A model-free reader that names the place except on specified facts."""

    def __init__(self, facts, wrong=()):
        self.facts, self.wrong = facts, wrong

    def ask(self, template, facts, extra=""):
        answers = [[] for _ in vr.KINDS]
        answers[w29.WHERE] = ["garden" if fact in self.wrong else fact["place"] for fact in facts]
        return answers


@pytest.mark.parametrize("miss_repeats", [False, True])
def test_swaps_recreating_held_out_sentences_still_count(miss_repeats):
    facts = vr.draw_facts(200, seed=9, part="test")
    swapped = w29.swapped(facts, "place")
    repeats = [(i, facts.index(f)) for i, f in enumerate(swapped) if f in facts]
    assert repeats == [(51, 71), (173, 174)]
    wrong = [facts[71], facts[174]] if miss_repeats else []
    where = PlaceStudy(facts, wrong).where(w29.swap_test)
    for order in ("place last", "place first"):
        found = where[order]["names the new place after a swap"]
        assert found["n"] == 200
        assert found["rate"] == (198 if miss_repeats else 200) / 200
        assert found["interval"] == core.wilson(198 if miss_repeats else 200, 200)


def test_combined_call_counts_the_learners_own_swaps(monkeypatch):
    # Every swap reproduces an original. "office" itself occurs twice.
    monkeypatch.setattr(w29, "SWAPS", [("place first", "place")])
    facts = [
        {"person": "Emma", "verb": "left", "thing": "key", "place": place}
        for place in ("office", "park", "garden", "office")
    ]
    study = PlaceStudy(facts, wrong=[facts[1]])  # park and garden both elicit "garden"
    first = study.where(w29.swap_test)["place first"]  # park, garden, office, park
    assert first["names the new place after a swap"] == w29.rate([False, True, True, False])
    assert first["changes after another"]["place"] == w29.rate([True, False, True, True])

    def interleaved(ask, sentences, slot):
        pairs = zip(sentences, w29.swapped(sentences, slot), strict=True)
        answers = [ask([new, old]) for old, new in pairs]
        return sum(a != b for a, b in answers) / len(answers)

    assert study.where(interleaved)["place first"] == first

    # Pick the last eligible partner and return a scalar Tensor in one combined call.
    monkeypatch.setattr(random, "choice", lambda choices: choices[-1])
    last = study.where(in_one_call)["place first"]  # garden, office, office, garden
    assert last["names the new place after a swap"] == w29.rate([True] * 4)
    assert last["changes after another"]["place"] == w29.rate([True] * 4)


def test_incomplete_swaps_cannot_silently_change_the_denominator():
    def incomplete(ask, sentences, slot):
        ask(sentences)
        ask(w29.swapped(sentences, slot)[:-1])
        return 0

    study = PlaceStudy(vr.draw_facts(200, seed=9, part="test"))
    with pytest.raises(ValueError, match="one swap"):
        study.where(incomplete)
    # The deliberate mistake in the notebook compares only the original answers.
    for row in study.where(broken()).values():
        assert "names the new place after a swap" not in row


def test_every_word_is_one_token(model):
    for word in (*vr.PEOPLE, *vr.THINGS, *vr.PLACES, vr.UNKNOWN):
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
    result, percent = core.saved("W29"), w29.percent
    text, printed = guide(), f"{w29.summary(result)}\n{w29.more(result)}"
    (first,), (extra,) = result["readers"], result["extra words"]
    where = {name: row["changes after another"] for name, row in first["where"].items()}
    right = [percent(first["right"][kind]["rate"]) for kind in vr.KINDS]
    front, probe = first["where"]["place first"], result["linear probes"]
    ends = {f" {name}": row["names the right place"] for name, row in extra.items()}
    asked = "today", "by accident", "place first"
    ends[""] = first["where"]["place last"]["names the right place"]
    examples = dict(result["examples"])
    drink = examples.pop("Emma left the X in the office by accident.")[0]
    examples.pop("Emma left the X in the office today.")
    swapped, same = where["no place"]["thing"], result["always the same place"]
    new = front["names the new place after a swap"]
    last = first["where"]["place last"]["names the new place after a swap"]
    changed = where["place first"]["place"]
    thing, person = (percent(where["place last"][kind]["rate"]) for kind in ("thing", "person"))
    quotes = [
        "{} of the people, {} of the things and {} of the places".format(*right),
        f"changes it for {round(swapped['rate'] * swapped['n'])} of {swapped['n']} sentences",
        f"for {percent(where['place first']['thing']['rate'])} of those with the place in front",
        f"the right place in only {percent(front['names the right place']['rate'])} of the",
        f"Always saying *{same['word']}* would score {percent(same['rate'])}",
        (
            f"Another place does change {percent(changed['rate'])} of these answers "
            f"({round(changed['rate'] * changed['n'])} of {changed['n']})"
        ),
        (
            f"names the new place in {round(new['rate'] * new['n'])} of {new['n']} swaps "
            f"({percent(new['rate'])}) with the place in front and "
            f"{round(last['rate'] * last['n'])} of {last['n']} with it last"
        ),
        f"Your run counts all {changed['n']} swaps for both questions",
        "Other choices work too and can change your results",
        f"by accident.*, it says *{drink}*",
        f"instead of {thing} and {person}",
        *(f"| *{text}* | {' | '.join(row)} |" for text, row in examples.items()),
        "| Reader | {} | {} | {} |".format(
            *(percent(ends[ending]["rate"]) for ending in (" today", " by accident")),
            percent(front["names the right place"]["rate"]),
        ),
        *(
            f"| {label} | {' | '.join(percent(probe[x][name]['rate']) for x in asked)} |"
            for label, name in {
                "Probe, trained on the reader's sentences": w29.OWN,
                "Separate probe for each pattern, 1,000 training examples each": w29.SAME,
            }.items()
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    # The first two percentages are quoted from 7.3.
    text = text.replace("59% of the animals and 56% of the cities", "")
    numbers = set(re.findall(r"\d+(?=%)", text.split("**Break it.**")[0]))
    assert not [number for number in numbers if number not in printed]


def test_the_first_printout_keeps_later_answers_back():
    """The guide asks about words after the place once the learner has seen the figure."""
    result = core.saved("W29")
    first, later = w29.summary(result), w29.more(result)
    for words in ("today", "by accident", "probe"):
        assert words not in first and words in later
    assert "Reference swaps always take the next different word" in first


def test_summary_shows_each_readers_denominators_in_both_word_orders():
    saved = core.saved("W29")["readers"][0]
    full = deepcopy(saved)
    for order in ("place last", "place first"):
        full["where"][order][w29.NEW_PLACE] = w29.rate([True] * 200)
    assert "omit swaps" not in w29.summary({"readers": [full]})
    text = w29.summary({"readers": [full, saved]})
    assert "omit swaps that recreate an original sentence" in text
    assert re.findall(r"correct / swaps scored\s+(\S+)\s+(\S+)", text) == [
        ("200/200", "198/198"),
        ("200/200", "10/198"),
    ]
    assert len(re.findall(r"swaps checked for a change\s+200\s+200", text)) == 2


def test_saved_swaps_keep_their_own_denominators_and_intervals():
    saved = [core.saved("W29")["readers"][0]["where"]]
    saved.extend(
        readers[w29b.ONE_ORDER]["swaps"]
        for model in core.saved("W29_models").values()
        for readers in model["seeds"].values()
    )
    assert len(saved) == 6
    for where in saved:
        for order, row in where.items():
            assert all(change["n"] == 200 for change in row["changes after another"].values())
            if order == "no place":
                assert w29.NEW_PLACE not in row
                continue
            new = row[w29.NEW_PLACE]
            assert new["n"] == 198
            hits = round(new["rate"] * new["n"])
            assert new["rate"] == core.readable(hits / new["n"])
            assert new["interval"] == core.readable(core.wilson(hits, new["n"]))


def test_the_first_probe_had_the_same_training_as_the_reader():
    """Otherwise the comparison says something about the training and not about the vector."""
    rows = w29b.rows(both_orders=False)
    facts = vr.draw_facts(w29.SENTENCES, seed=100)
    assert [text for text, _ in rows] == vr.write(vr.FULL, facts)
    assert [said[w29.WHERE] for _, said in rows] == [fact["place"] for fact in facts]
    known = {tuple(fact.items()) for fact in vr.draw_facts(1000, seed=101)}
    tested = {tuple(fact.items()) for fact in vr.draw_facts(w29.TESTED, seed=9, part="test")}
    assert not tested & (known | {tuple(fact.items()) for fact in facts})


def test_only_a_probe_with_the_right_sentences_finds_the_place():
    result = core.saved("W29")
    reader = {name: row["names the right place"] for name, row in result["extra words"][0].items()}
    reader["place first"] = result["readers"][0]["where"]["place first"]["names the right place"]
    for name, row in result["linear probes"].items():
        assert row[w29.SAME]["rate"] == 1 and row[w29.OWN]["interval"][1] < 0.5
        assert row[w29.OWN]["rate"] - reader[name]["rate"] < 0.15


def test_the_reader_does_what_the_guide_says_in_words():
    """In W29's own run and in its other seed, which only the three models' file has."""
    result = core.saved("W29")
    other = core.saved("W29_models")["GPT-2"]["seeds"]["1"][w29b.ONE_ORDER]["swaps"]
    for where in (result["readers"][0]["where"], other):
        swaps = {name: row["changes after another"] for name, row in where.items()}
        last, front = swaps["place last"], swaps["place first"]
        assert last["place"]["rate"] == 1 and last["thing"]["rate"] + last["person"]["rate"] < 0.05
        assert min(swaps["no place"]["thing"]["rate"], front["thing"]["rate"]) > 0.9
        assert where["place first"]["names the right place"]["rate"] < 0.12
    lengths = result["times as likely as its best rival"][0]["place last"]
    assert min(lengths[kind]["after"] - lengths[kind]["before"] for kind in ("thing", "person")) > 0
    for row in result["extra words"][0].values():
        assert row["names the right place"]["rate"] < 0.5
    controls = result["controls"]
    assert controls["first word's vector"] == controls["without the matrix"] == 0


def test_the_figure_draws():
    assert w29.draw(core.saved("W29")).axes
