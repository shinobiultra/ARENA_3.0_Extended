"""Check W25's second exercise against wrong answers, the stock models and its saved results."""

import functools
import inspect
import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from torch.testing import assert_close

from . import decoders, w25b
from . import gpt2_circuits as gpt2


@pytest.fixture(scope="module", params=["GPT-2", "SmolLM2"])
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"w25b": w25b}
    exec(dedent(w25b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_side_effects"]


# The exercise


def with_lists(edited, new_answer, facts, before, after):
    """Collect the survivors of each group first, then count."""

    def group(fact):
        if not fact.country:
            return "unrelated"
        same = fact.country == edited.country, fact.question == edited.question
        return {(True, False): "same country", (False, True): "same question"}.get(same, "neither")

    fair = [
        (fact, new)
        for fact, old, new in zip(facts, before, after, strict=True)
        if fact != edited and old == fact.answer != new_answer
    ]
    counts = {}
    for name in reversed(w25b.GROUPS):
        kept = [new == fact.answer for fact, new in fair if group(fact) == name]
        counts[name] = kept.count(False), len(kept)
    return counts


def changed(old, new):
    """The right answer with one line changed."""
    source = inspect.getsource(w25b.side_effects)
    assert source.count(old) == 1
    namespace = dict(vars(w25b))
    exec(source.replace(old, new), namespace)  # noqa: S102
    return namespace["side_effects"]


def edited_among_the_capitals(edited, new_answer, facts, before, after):
    counts = w25b.side_effects(edited, new_answer, facts, before, after)
    broken, counted = counts["same question"]
    return {**counts, "same question": (broken + 1, counted + 1)}


def without_the_first(edited, new_answer, facts, before, after):
    return w25b.side_effects(edited, new_answer, facts[1:], before[1:], after[1:])


def trusts_the_country(edited, new_answer, facts, before, after):
    """Count what the model got wrong before, if it's about the edited country."""
    known = [
        fact.answer if fact.country == edited.country else old
        for fact, old in zip(facts, before, strict=True)
    ]
    return w25b.side_effects(edited, new_answer, facts, known, after)


def unrelated_among_neither(edited, new_answer, facts, before, after):
    counts = w25b.side_effects(edited, new_answer, facts, before, after)
    both = zip(counts["neither"], counts["unrelated"], strict=True)
    return {**counts, "neither": tuple(map(sum, both)), "unrelated": (0, 0)}


@pytest.mark.parametrize(
    "answer", [w25b.side_effects, with_lists, changed("new != fact.answer", "new != old")]
)
def test_check_accepts_correct_answers(answer):
    w25b.check(answer)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Not yet: you counted"),
        (changed("fact == edited or ", ""), "the edited fact itself"),
        (changed("old != fact.answer or ", ""), "got wrong before"),
        (edited_among_the_capitals, "the edited fact itself"),
        (unrelated_among_neither, 'belong to "unrelated"'),
        (without_the_first, "Not yet: you counted"),
        (trusts_the_country, "Not yet: you counted"),
        (changed(" or fact.answer == new_answer", ""), "already 'Oz'"),
        (changed("new != fact.answer", "new == new_answer"), "but isn't 'Oz'"),
        (changed("new != fact.answer", "new == fact.answer"), "survived"),
        (changed("fact.country == edited.country", "fact.question == edited.question"), "Not yet"),
        (changed("for group in GROUPS}", "for group in GROUPS if counted[group]}"), "empty groups"),
        (lambda *_: None, "Return a dictionary"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w25b.check(mistake)


# The experiment


def test_the_countries_and_facts():
    assert len(w25b.CAPITALS) == 60
    assert set(w25b.LANGUAGES) | set(w25b.CONTINENTS) <= set(w25b.CAPITALS)
    assert len(w25b.CONTINENTS) == 52
    assert len(set(w25b.CAPITALS.values())) == len(w25b.CAPITALS)
    # "names none of our 60 countries"
    assert not set(w25b.CAPITALS) & set(re.findall(r"\w+", w25b.course_text()))


@torch.no_grad()
def test_padding_and_edits_match_the_stock_model(model):
    """Change the weight for real, run each prompt alone, and compare the most likely words."""
    layer = w25b.LAYER[model.name]
    prompts = [
        "The government of France meets in its capital,",
        "Barack",
        "The official language of Cuba is",
    ]
    texts = w25b.Texts(model, layer, prompts)
    generator = torch.Generator().manual_seed(0)
    key = texts.keys[0, 4]
    change = gpt2.rank_one_edit(key, torch.randn(model.width, generator=generator))
    weight = w25b.writer(model, layer).weight
    whole = weight.clone()
    for edit in (None, change):
        if edit is not None:
            weight.add_(edit if model.name == "GPT-2" else edit.T)
        try:
            alone = torch.cat([model.states(model.encode([one]))[:, -1, -1] for one in prompts])
        finally:
            weight.copy_(whole)
        added = None if edit is None else texts.keys @ edit
        assert_close(texts.last(added), w25b.final_norm(model)(alone), atol=5e-3, rtol=1e-3)
        assert_close(texts.logits(edit), model.lens(alone), atol=2e-2, rtol=2e-3)


@torch.no_grad()
def test_every_edit_reaches_the_goal_and_not_more(model):
    """The solved readers give the edits of the first exercise, up to their scale."""
    setup = w25b.Setup(model.name, edits=2)
    generator = torch.Generator().manual_seed(0)
    size = setup.keys.shape[1]
    protect = w25b.moment(torch.randn(2 * size, size, generator=generator))
    for second_moment in (None, protect):
        for row, change in enumerate(setup.changes(second_moment)):
            margin = setup.asked.last(setup.asked.keys @ change)[row] @ setup.directions[row]
            assert margin == pytest.approx(w25b.GOAL, abs=0.05)
            assert margin >= w25b.GOAL - 1e-3
            first = gpt2.rank_one_edit(setup.keys[row], setup.values[row], second_moment)
            assert_close(change / change.norm(), first / first.norm(), atol=1e-4, rtol=1e-2)
    direction = setup.average_key("The official language of {} is")
    for change in setup.changes(direction):  # this edit can't read the direction any more
        assert (direction @ change).norm() < 1e-3 * direction.norm() * change.norm()


def everything(edited, new_answer, facts, before, after):
    """Count every fact, even the edited one."""
    counts = {group: [0, 0] for group in w25b.GROUPS}
    for fact, new in zip(facts, after, strict=True):
        found = counts[w25b.group_of(edited, fact)]
        found[0] += new != fact.answer
        found[1] += 1
    return {group: tuple(found) for group, found in counts.items()}


def without_the_country(edited, new_answer, facts, before, after):
    """Leave out all facts about the edited country, so that one group is empty."""
    return {**w25b.side_effects(edited, new_answer, facts, before, after), "same country": (0, 0)}


def test_every_choice_can_be_shown():
    """The notebook runs the experiment before the check, so that you see what your choice does."""
    try:
        setup = w25b.Setup("GPT-2", edits=2)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    moments = dict.fromkeys(w25b.METHODS)  # all three are the plain edit here
    changes = setup.changes(None)
    setup.changes = lambda protect: changes
    setup.answers = functools.cache(setup.answers)
    for choice in (broken(), everything, without_the_country):
        result = gpt2.readable({"GPT-2": w25b.compare(setup, choice, moments)})
        text = w25b.summary(result)
        assert ("nothing counted" in text) == (choice is without_the_country)
        plt.close(w25b.draw(result))


# Saved results


@pytest.fixture(scope="module")
def saved():
    return w25b.core.saved("W25b")["GPT-2"]


def guide():
    text = (w25b.core.HERE / "README.md").read_text(encoding="utf-8")
    second = text.split("\n## W25 ·")[1].split("\n### Second exercise")[1]
    return second.split("\n### Looking back")[0]


def test_guide_quotes_the_saved_result(saved):
    plain, course, countries = saved["methods"].values()
    text = guide()

    def count(method, group, way="of its kind"):
        found = method["broken"][way][group]
        return found["broken"], found["counted"]

    def became(method):
        return [one for one in method["own answers"] if one["before"] != one["after"]]

    third = count(plain, "neither", "of all words")
    quotes = [
        f"({countries['size']:.1f} against {plain['size']:.1f})",
        f"none of the {count(countries, 'same question')[1]} other capitals",
        f"The plain edit breaks {count(plain, 'same question')[0]} of them",
        f"from course text {count(course, 'same question')[0]}",
        "break the same {} of {} answers".format(*count(plain, "same country")),
        "to break {} of {} answers in the third group".format(*third),
        "the three edits break {}, {} and {} of the 264 capitals".format(
            *(count(one, "same question", "of all words")[0] for one in (plain, course, countries))
        ),
        "wins after {}, {} and {} of the 12 edits".format(
            *(one["took hold"] for one in (plain, course, countries))
        ),
        f"after {saved['edits']} edits without a failure, up to 3/{saved['edits']}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "mostly because a quotation mark took over"
    took_over = plain["took over from a language or continent"]
    assert took_over['"'] > sum(took_over.values()) / 2
    assert count(countries, "same question")[0] == 0
    assert became(plain) == became(course) == became(countries)
    assert len(became(plain)) == count(plain, "same country")[0]
    story = {(one["country"], one["new capital"], one["after"]) for one in became(plain)}
    assert {("Italy", "Madrid", "Spanish"), ("Japan", "Paris", "French")} < story
    assert ("Japan", "Paris", "Europe") in story
    assert countries["size"] == pytest.approx(3 * plain["size"], rel=0.05)
    assert saved["example"]["new"] == "Warsaw"


def test_guide_quotes_the_longer_run(saved):
    models = w25b.core.saved("W25_models")
    text = guide()
    capital, language = "C from the capital question", "C from the language question"
    notebook, *others = models["GPT-2"].values()

    def capitals(method, way="of its kind"):
        found = method["broken"][way]["same question"]
        return found["broken"], found["counted"]

    def languages(runs, name):
        found = [w25b.own_language(run["methods"][name]) for run in runs]
        return tuple(map(sum, zip(*found, strict=True)))

    methods = notebook["methods"]
    # `try_text` gives these numbers in the notebook, because both use the same setup.
    for name, again in (("plain", "plain"), (capital, "careful, other countries")):
        assert methods[name]["size"] == pytest.approx(saved["methods"][again]["size"], rel=1e-3)
        assert methods[name]["own answers"] == saved["methods"][again]["own answers"]
    quotes = []
    for name, sentence in (
        (capital, notebook["sentence"]),
        (language, w25b.OTHERS["language"][0]),
    ):
        counts = (
            w25b.own_language(methods[name]),
            capitals(methods[name]),
            capitals(methods[name], "of all words"),
        )
        cells = [f"*{sentence}*", *("{} of {}".format(*pair) for pair in counts)]
        quotes.append(f"| {' | '.join(cells)} |")
    one, other = (
        methods[f"{ask} question, only the average key"] for ask in ("capital", "language")
    )
    quotes += [
        f"({one['size']:.1f} instead of {methods[capital]['size']:.1f})",
        "the first $C$ breaks {} of {} own languages in GPT-2".format(*languages(others, capital)),
        "In SmolLM2 it's {} of {}, and again none.".format(
            *languages(models["SmolLM2"].values(), capital)
        ),
        "the second $C$ breaks {} of its {} other capitals".format(
            *capitals(others[0]["methods"][language], "of all words")
        ),
        f"wins after only {others[0]['methods'][language]['took hold']} of {others[0]['edits']}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert capitals(one)[0] == capitals(other)[0] == w25b.own_language(other)[0] == 0
    assert capitals(other, "of all words")[0] == 7  # "seven of those capitals lose"
    for runs in models.values():
        assert languages(runs.values(), language)[0] == 0


def test_no_interval_where_nothing_broke():
    row = {"broken": 0, "counted": 264, "interval": [0.0, 0.0]}
    assert w25b.share_broken(row) == "0 of 264"
    assert w25b.share_broken(row | {"counted": 0}) == "nothing counted"
    assert "[1, 11]%" in w25b.share_broken(row | {"broken": 15, "interval": [0.01, 0.11]})
    assert "3/12 = 25%" in w25b.after_no_failure(12)
