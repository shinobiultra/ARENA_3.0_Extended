"""Check W29's second exercise against wrong answers, its sentences, the port and its saved results."""

import re
from collections.abc import Callable
from inspect import getsource
from textwrap import dedent
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w29, w29_models, w29b
from . import gpt2_core as core
from . import vector_reader as vr

LAST = " {person} {verb} the {other} in the {place}."
# Two other fair templates. The garden stands before the full stop in neither of them.
TOPIC_FIRST = " The {other}, {person} {verb} in the {place}."
VERB_LAST = " In the {place}, the {other} {person} {verb}."


def broken():
    namespace = {}
    exec(dedent(w29b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_two_places"]


# The exercise


def variant(last=LAST, both=None, shares=None):
    """The right function with one part replaced."""

    def answer(ask, sentences, given):
        asked = (both or with_both_versions)(sentences)
        found = {}
        for name, template in (("given", given), ("own", last)):
            pairs = list(zip(ask(template, asked), asked, strict=True))
            true = sum(word == one["place"] for word, one in pairs) / len(pairs)
            other = sum(word == one["other"] for word, one in pairs) / len(pairs)
            found[name] = (shares or named)(true, other)
        return found

    return answer


def exchange(one):
    return {**one, "place": one["other"], "other": one["place"]}


def with_both_versions(sentences):
    return [*sentences, *map(exchange, sentences)]


def named(true, other):
    return {"true": true, "other": other, "neither": 1 - true - other}


def one_sentence_at_a_time(ask, sentences, given):
    found = {}
    for name, template in {"own": LAST, "given": given}.items():
        kinds = []
        for one in sentences:
            for version in (one, exchange(one)):
                (word,) = ask(template, [version])
                known = {version["place"]: "true", version["other"]: "other"}
                kinds.append(known.get(word, "neither"))
        found[name] = {
            kind: torch.tensor([one == kind for one in kinds]).double().mean()
            for kind in ("true", "other", "neither")
        }
    return found


@pytest.mark.parametrize(
    "answer",
    [
        w29b.two_places,
        variant(),
        variant(last=TOPIC_FIRST),
        variant(last=VERB_LAST),
        one_sentence_at_a_time,
    ],
)
def test_check_accepts_correct_answers(answer):
    w29b.check(answer)


def changes_its_input(ask, sentences, given):
    found = w29b.two_places(ask, sentences, given)
    for one in sentences:
        one["place"], one["other"] = one["other"], one["place"]
    return found


def only_the_given_template(ask, sentences, given):
    ask(given, with_both_versions(sentences))
    return dict.fromkeys(("given", "own"), named(1, 0))


def swapped_names(ask, sentences, given):
    found = w29b.two_places(ask, sentences, given)
    return {"given": found["own"], "own": found["given"]}


def changes_the_speaker(ask, sentences, given):
    return w29b.two_places(ask, [{**one, "person": "Zoe"} for one in sentences], given)


def asks_everything_twice(ask, sentences, given):
    return w29b.two_places(ask, [*sentences, *sentences], given)


def test_the_solution_needs_only_what_the_notebook_imports():
    names: dict[str, Any] = {"Callable": Callable, "torch": torch, "Tensor": torch.Tensor}
    exec(getsource(w29b.two_places), names)  # noqa: S102
    w29b.check(names["two_places"])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "That is neither place"),
        (variant(both=list), "in both versions"),
        # Four templates that aren't a fair control. In the first two, the garden is still last.
        (variant(last=" {person}, in the {place}, {verb} the {other}."), "Do their answers differ"),
        (variant(last=" {person} {verb}, in the {place}, the {other}."), "Do their answers differ"),
        (variant(last=" {person} {verb} the {place} in the {other}."), "it happened in"),
        (variant(last=" In the {place}, {person} {verb} the {other} today."), "the same words"),
        (variant(last=" In the {other}, {person} {verb} the {place}."), "it happened in"),
        (variant(last=" {person} {verb} a {other} in the {place}."), "the same words"),
        (variant(last="{person} {verb} the {other} in the {place}."), "with a space"),
        (variant(last=" {person} {verb} it in the {place}."), "both slots"),
        (changes_the_speaker, "keep everything else"),
        (asks_everything_twice, "once per template"),
        (variant(shares=lambda true, other: named(other, true)), "Something is swapped"),
        (variant(shares=lambda true, other: {"true": true, "other": other}), "Return"),
        (changes_its_input, "changed its sentences"),
        (only_the_given_template, "one of your own"),
        (swapped_names, "Something is swapped"),
        (lambda *x: dict.fromkeys(("given", "own"), named(0, 1)), "the template you were"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w29b.check(mistake)


@pytest.mark.parametrize("last", [LAST, TOPIC_FIRST, VERB_LAST])
def test_any_fair_template_runs_through_the_experiment(monkeypatch, last):
    """The pretend readers go by the spot. Their shares and the figure follow the template."""
    monkeypatch.setattr(w29, "trained", lambda seed: None)
    monkeypatch.setattr(
        w29b,
        "about_where",
        lambda reader, ending="", verb=None: (
            lambda template, facts: [w29b.spot(template, fact) for fact in facts]
        ),
    )
    result = w29b.experiment(two_places=variant(last=last), follow_up=False)
    assert result["templates"] == {w29b.FIRST: w29b.PLACE_FIRST, w29b.LAST: last}
    row = result["readers"][w29b.ONE_ORDER][w29b.AS_IT_IS]
    assert row[w29b.FIRST]["other"]["rate"] == 1
    assert row[w29b.LAST]["true"]["rate"] == last.endswith("{place}.")
    assert row[w29b.LAST]["other"]["rate"] == 0
    shown = vr.write(last, [{**w29b.EXAMPLE, "place": "OFFICE", "verb": "talked about"}])[0].strip()
    labels = [tick.get_text() for tick in w29b.draw(result).axes[0].get_yticklabels()]
    assert shown in labels and f"own template: {shown}" in w29b.summary(result)


# The sentences


def test_no_sentence_was_trained_on_and_the_two_orders_share_their_words():
    every = [*w29b.rows(False), *w29b.rows(True), *w29b.rows_with_two_places()]
    trained, tested = {text for text, _ in every}, w29b.sentences()
    asked = with_both_versions(tested)
    first, last = (vr.write(template, asked) for template in (w29b.PLACE_FIRST, LAST))
    assert not trained & {*first, *last}
    for a, b in zip(first, last, strict=True):
        assert sorted(re.findall(r"\w+", a.lower())) == sorted(re.findall(r"\w+", b.lower()))
    assert all(one["place"] != one["other"] for one in tested)
    known = {w29b.pair(one) for one in w29b.known(1000, seed=101)}
    assert not known & {w29b.pair(one) for one in tested}


def test_half_of_the_new_training_sentences_have_their_place_first():
    old, new = w29b.rows(False), w29b.rows(True)
    first = [text.startswith(" In the ") for text, _ in new]
    assert sum(first) == len(new) / 2 and len(new) == len(old) == w29.SENTENCES
    assert [said for _, said in old] == [said for _, said in new]


def test_the_third_reader_gets_as_many_sentences_and_every_second_one_has_two_places():
    rows = w29b.rows_with_two_places()
    two = [(text, said) for text, said in rows if said[1] == vr.UNKNOWN]
    assert len(rows) == w29.SENTENCES and len(two) == len(rows) / 2
    assert sum(text.startswith(" In the ") for text, _ in two) == len(two) / 2
    for text, (person, _, place) in two:
        assert f"in the {place}" in text.lower()
        assert re.search(rf"{person} talked about the (\w+)", text)[1] in {*vr.PLACES} - {place}


def test_the_changes_reach_the_sentence(monkeypatch):
    asked = []
    monkeypatch.setattr(vr, "Prompts", lambda texts: None)
    monkeypatch.setattr(vr, "collect", lambda texts: asked.extend(texts) or texts)

    class Office:
        def answer(self, prompts, texts):
            return [["office"] * len(texts)], None

    for ending, verb in w29b.CHANGES.values():
        assert w29b.about_where(Office(), ending, verb)(w29b.PLACE_FIRST, [w29b.EXAMPLE])
    assert asked == [
        " In the office, Emma talked about the garden.",
        " In the office, Emma talked about the garden today.",
        " In the office, Emma left the garden.",
    ]


def test_the_interval_resamples_sentences_with_both_versions():
    tested = w29b.sentences()

    def office(template, facts):
        return ["office" if "office" in one.values() else "nowhere" for one in facts]

    shares = w29b.measure(w29b.two_places, office, tested)["place first"]
    has = [("office" in one.values()) / 2 for one in tested]
    assert shares["true"]["rate"] == shares["other"]["rate"] == pytest.approx(sum(has) / len(has))
    assert shares["true"]["interval"] == core.interval(torch.tensor(has))
    assert shares["answers"] == 2 * len(tested)
    assert shares["says most often instead"]["word"] == "nowhere"


# The port to other models


@pytest.mark.parametrize("name", decoders.MODELS)
def test_a_ported_model_runs_like_the_stock_one(name):
    before = vr.core, vr.READ_AFTER, vr.WRITE_BEFORE, vr.VECTORS
    try:
        with w29_models.reading(name) as model, torch.no_grad():
            texts = [" Emma left the drink in the office.", " Tom kept the hat in the garden."]
            tokens = model.encode(texts)
            resid, kept = model.embed(tokens), []
            for index in range(model.LAYERS):
                resid, pair = model.run_block(index, resid)
                kept.append(pair)
            alone = model.embed(tokens)[:, -1:]
            for index, (key, value) in enumerate(kept):
                earlier = key[:, :, :-1], value[:, :, :-1]
                alone, _ = model.run_block(index, alone, earlier)
            stock = model.decoder.model(tokens).logits
            assert_close(model.lens(resid), stock, atol=5e-3, rtol=1e-4)
            assert_close(model.lens(alone[:, 0]), stock[:, -1], atol=5e-3, rtol=1e-4)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")
    after = vr.core, vr.READ_AFTER, vr.WRITE_BEFORE, vr.VECTORS
    assert after == before


# The guide


def guide() -> str:
    """W29's second exercise."""
    section = (core.HERE / "README.md").read_text(encoding="utf-8").split("\n## W29")[1]
    return section.split("### Second exercise")[1].split("### Bonus")[0]


def span(row) -> str:
    low, high = (round(100 * bound) for bound in row["interval"])
    return f"[{low}, {high}]"


def of_three(shares) -> str:
    """The true place, the other place and neither, as in the guide's tables."""
    return " / ".join(w29.percent(shares[kind]["rate"]).rstrip("%") for kind in w29b.KINDS)


def test_guide_quotes_the_saved_results():
    result, text, percent = core.saved("W29b"), guide(), w29.percent
    first, second, third = (result["readers"][name] for name in w29b.SHOWN)
    talked, today = first[w29b.AS_IT_IS], first[w29b.TODAY][w29b.FIRST]
    named = talked[w29b.FIRST]["other"]
    old, new = (percent(row["one place"][w29b.FIRST]["rate"]) for row in (first, second))
    probe, reader = (
        [row[x][w29b.FIRST]["true"] for x in (w29b.AS_IT_IS, w29b.KNOWN_VERB)]
        for row in (result["probes"]["found"], third)
    )
    quotes = [
        f"That's the garden, for {percent(named['rate'])} {span(named)} of the sentences",
        "the reader names it for {}, the garden for only {}".format(
            *(percent(talked[w29b.LAST][kind]["rate"]) for kind in ("true", "other"))
        ),
        w29b.example_of(LAST, w29b.AS_IT_IS).replace("OFFICE", "office"),
        f"names the office for {percent(third[w29b.AS_IT_IS][w29b.FIRST]['true']['rate'])}",
        f"only {percent(today['other']['rate'])} still name the garden",
        f"{percent(today['neither']['rate'])} name neither place",
        f"it's now right for {new} instead of {old}",
        f"the third reader's {result['probes']['sentences']:,} sentences",
        f"With known verbs, such as *left*, it's {percent(probe[1]['rate'])} {span(probe[1])}",
        f"and the reader gets {percent(reader[1]['rate'])}.",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # What the guide says in words.
    for change in (w29b.AS_IT_IS, w29b.KNOWN_VERB):
        shares = second[change][w29b.FIRST]
        assert shares["other"]["rate"] > shares["true"]["rate"] + 0.1
    trained, known = (third[x][w29b.FIRST]["true"] for x in (w29b.AS_IT_IS, w29b.KNOWN_VERB))
    assert trained["interval"][0] > known["interval"][1]
    assert third[w29b.AS_IT_IS][w29b.FIRST]["other"]["rate"] < trained["rate"] - 0.1
    assert third[w29b.KNOWN_VERB][w29b.FIRST]["other"]["rate"] > known["rate"] + 0.1
    assert "in 240 of 240 sentences" in text and probe[0]["rate"] == 1
    for fits, one, other in zip(
        result["probes"]["five more fits"].values(), probe, reader, strict=True
    ):
        assert len(fits) == 5 and other["interval"][1] + 0.3 < min(fits)
        assert abs(min(fits) - one["rate"]) < 0.05
    assert vr.RIDGES[-1] < result["probes"]["ridge"] < vr.RIDGES[0]
    assert result["templates"] == {w29b.FIRST: w29b.PLACE_FIRST, w29b.LAST: LAST}
    assert w29b.PLACE_FIRST in text


def test_the_first_printout_keeps_the_probe_back():
    result = core.saved("W29b")
    assert "probe" not in w29b.summary(result) and "probe" in w29b.more(result)


def test_a_known_verb_is_more_than_left():
    """These rows pool the verbs of the training sentences, so no label may say only *left*."""
    verbs = {fact["verb"] for fact in w29b.sentences()}
    assert verbs == set(vr.VERBS) and w29b.CHANGES[w29b.KNOWN_VERB] == ("", None)
    assert "Emma left/saw/... the garden" in w29b.example_of(w29b.PLACE_FIRST, w29b.KNOWN_VERB)
    assert not re.search(r"With \*left\*|reader, \*left\*", guide())


def test_guide_quotes_the_three_models():
    first, models, text = core.saved("W29b"), core.saved("W29_models"), guide()

    def runs(name):
        """Both seeds. W29b holds GPT-2's first."""
        seeds = list(models[name]["seeds"].values())
        return [first["readers"], *seeds] if name == "GPT-2" else seeds

    probes = [models[name]["probes"]["found"][w29b.KNOWN_VERB][w29b.FIRST] for name in models]
    assert f"| Probe on its sentences, known verbs | {' | '.join(map(of_three, probes))} |" in text
    lines = {
        "First reader, known verbs": (w29b.ONE_ORDER, w29b.KNOWN_VERB),
        "Second reader, known verbs": (w29b.BOTH_ORDERS, w29b.KNOWN_VERB),
        "Third reader, known verbs": (w29b.TWO_PLACES, w29b.KNOWN_VERB),
        "Third reader, *talked about*": (w29b.TWO_PLACES, w29b.AS_IT_IS),
    }
    moves = []
    for label, (reader, change) in lines.items():
        cells = " | ".join(of_three(runs(name)[0][reader][change][w29b.FIRST]) for name in models)
        assert f"| {label} | {cells} |" in text
        for a, b in ([run[reader][change][w29b.FIRST] for run in runs(name)] for name in models):
            moves += [abs(a[kind]["rate"] - b[kind]["rate"]) for kind in w29b.KINDS]
    assert f"by up to {round(100 * max(moves))} points" in text
    # In words, for both seeds of every model.
    for name in models:
        for run in runs(name):
            shares = run[w29b.ONE_ORDER][w29b.KNOWN_VERB][w29b.FIRST]
            assert shares["other"]["rate"] > 2 * shares["true"]["rate"]
            third = run[w29b.TWO_PLACES]
            trained, known = (
                third[x][w29b.FIRST]["true"]["rate"] for x in (w29b.AS_IT_IS, w29b.KNOWN_VERB)
            )
            assert trained > known + 0.15
            found = models[name]["probes"]["found"][w29b.KNOWN_VERB][w29b.FIRST]["true"]
            assert found["interval"][0] > third[w29b.KNOWN_VERB][w29b.FIRST]["true"]["interval"][1]
            if name != "GPT-2":
                for reader in (w29b.BOTH_ORDERS, w29b.TWO_PLACES):
                    shares = run[reader][w29b.KNOWN_VERB][w29b.FIRST]
                    assert shares["true"]["rate"] > shares["other"]["rate"]


def test_the_figures_draw():
    assert w29b.draw(core.saved("W29b")).axes
    assert w29_models.draw(core.saved("W29_models")).axes
