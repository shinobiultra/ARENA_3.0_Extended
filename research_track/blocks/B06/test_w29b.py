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


def broken():
    namespace = {}
    exec(dedent(w29b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_two_places"]


# The exercise


def variant(last=LAST, both=None, shares=None):
    """The right function with one part replaced."""

    def answer(ask, sentences, place_first):
        asked = (both or with_both_versions)(sentences)
        found = {}
        for name, template in (("place first", place_first), ("place last", last)):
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


def one_sentence_at_a_time(ask, sentences, place_first):
    found = {}
    for name, template in {"place last": LAST, "place first": place_first}.items():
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


@pytest.mark.parametrize("answer", [w29b.two_places, variant(), one_sentence_at_a_time])
def test_check_accepts_correct_answers(answer):
    w29b.check(answer)


def changes_its_input(ask, sentences, place_first):
    found = w29b.two_places(ask, sentences, place_first)
    for one in sentences:
        one["place"], one["other"] = one["other"], one["place"]
    return found


def only_the_given_order(ask, sentences, place_first):
    ask(place_first, sentences)
    return dict.fromkeys(("place first", "place last"), named(1, 0))


def swapped_names(ask, sentences, place_first):
    found = w29b.two_places(ask, sentences, place_first)
    return {"place first": found["place last"], "place last": found["place first"]}


def changes_the_speaker(ask, sentences, place_first):
    return w29b.two_places(ask, [{**one, "person": "Zoe"} for one in sentences], place_first)


def asks_everything_twice(ask, sentences, place_first):
    return w29b.two_places(ask, [*sentences, *sentences], place_first)


def test_the_solution_needs_only_what_the_notebook_imports():
    names: dict[str, Any] = {"Callable": Callable, "torch": torch, "Tensor": torch.Tensor}
    exec(getsource(w29b.two_places), names)  # noqa: S102
    w29b.check(names["two_places"])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "That is neither place"),
        (variant(both=list), "in both versions"),
        (variant(last=" In the {other}, {person} {verb} the {place}."), "it happened in"),
        (variant(last=" {person} {verb} the {place} in the {other}."), "still comes first"),
        (variant(last=" {person} {verb} a {other} in the {place}."), "the same words"),
        (variant(last="{person} {verb} the {other} in the {place}."), "with a space"),
        (variant(last=" {person} {verb} it in the {place}."), "both slots"),
        (changes_the_speaker, "keep everything else"),
        (asks_everything_twice, "once per template"),
        (variant(shares=lambda true, other: named(other, true)), "Something is swapped"),
        (variant(shares=lambda true, other: {"true": true, "other": other}), "Return"),
        (changes_its_input, "changed its sentences"),
        (only_the_given_order, "Use two templates"),
        (swapped_names, "Something is swapped"),
        (
            lambda *x: dict.fromkeys(("place first", "place last"), named(0, 1)),
            "the template you were",
        ),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w29b.check(mistake)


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


def test_guide_quotes_the_saved_results():
    result, text = core.saved("W29b"), guide()
    percent = w29.percent
    one, both = (result["readers"][name] for name in (w29b.ONE_ORDER, w29b.BOTH_ORDERS))
    (true, other), (chosen, wrong) = (
        [row["two places"]["place first"][kind] for kind in ("true", "other")]
        for row in (one, both)
    )
    last = one["two places"]["place last"]["true"]
    plain, fair = result["probes"].values()
    old, new = (percent(row["one place"]["place first"]["rate"]) for row in (one, both))
    quotes = [
        f"names the right one {new} of the time instead of {old}",
        f"the other one {percent(other['rate'])} of the time {span(other)}",
        f"the true one {percent(true['rate'])} of the time",
        f"it's right for {percent(last['rate'])}",
        f"names that one for {percent(chosen['rate'])} {span(chosen)}",
        f"the other one for {percent(wrong['rate'])} {span(wrong)}",
        f"finds it for {percent(fair['place first']['true']['rate'])} of the new sentences",
        f"names the *other* place {percent(plain['place first']['other']['rate'])} of the time",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # What the guide says in words.
    assert fair["place last"]["true"]["rate"] == 1
    assert set(result["examples"][w29b.BOTH_ORDERS].values()) == {"office"}
    assert w29b.PLACE_FIRST in text


def test_guide_quotes_the_three_models():
    first, models, text = core.saved("W29b"), core.saved("W29_models"), guide()
    names = list(models)

    def runs(name):
        """Both seeds. W29b holds GPT-2's first."""
        seeds = list(models[name]["seeds"].values())
        return [first["readers"], *seeds] if name == "GPT-2" else seeds

    def one(readers, label):
        return readers[label]["one place"]["place first"]["rate"]

    def two(readers, label, kind):
        return readers[label]["two places"]["place first"][kind]["rate"]

    rows = {
        "First reader, one place: right": lambda r: one(r, w29b.ONE_ORDER),
        "First reader, two places: the other one": lambda r: two(r, w29b.ONE_ORDER, "other"),
        "First reader, two places: neither": lambda r: two(r, w29b.ONE_ORDER, "neither"),
        "Second reader, one place: right": lambda r: one(r, w29b.BOTH_ORDERS),
        "Second reader, two places: the true one": lambda r: two(r, w29b.BOTH_ORDERS, "true"),
        "Second reader, two places: the other one": lambda r: two(r, w29b.BOTH_ORDERS, "other"),
    }
    assert f"| The true place comes first | {' | '.join(names)} |" in text
    moves = []
    for label, value in rows.items():
        cells = " | ".join(w29.percent(value(runs(name)[0])) for name in names)
        assert f"| {label} | {cells} |" in text
        moves += [abs(value(a) - value(b)) for a, b in map(runs, names)]
    assert f"by up to {round(100 * max(moves))} points" in text
    lost = runs("SmolLM2")[0][w29b.ONE_ORDER]["two places"]["place first"]
    instead = lost["says most often instead"]
    assert f"says *{instead['word']}* for {instead['times']} of {lost['answers']}" in text
    probes = [first["probes"], *(row["probes"] for row in models.values())]
    fair = [row["from sentences with two places"]["place first"]["true"]["rate"] for row in probes]
    assert f"the true one at least {w29.percent(min(fair))} of the time" in text
    # In words: GPT-2's reader names the last place, SmolLM2's is lost, and in both seeds.
    for readers in runs("GPT-2"):
        assert two(readers, w29b.ONE_ORDER, "other") > 0.7
    for readers in runs("SmolLM2"):
        assert two(readers, w29b.ONE_ORDER, "neither") > 0.8
    for name in names:
        for readers in runs(name):
            assert one(readers, w29b.BOTH_ORDERS) >= 0.7
            assert two(readers, w29b.BOTH_ORDERS, "true") < 0.35


def test_the_figures_draw():
    assert w29b.draw(core.saved("W29b")).axes
    assert w29_models.draw(core.saved("W29_models")).axes
