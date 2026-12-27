"""Check W25's second exercise against wrong answers, the stock models and its saved results."""

import functools
import inspect
import re
from textwrap import dedent
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from torch.testing import assert_close

from . import decoders, w25_models, w25b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core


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
        (
            changed("fact.answer == new_answer", "fact.answer == new_answer == new"),
            "already 'Pyrus'",
        ),
        (changed("new != fact.answer", "new == new_answer"), "but isn't 'Oz'"),
        (
            changed(
                "new != fact.answer",
                "new == new_answer if group == 'same country' else new != fact.answer",
            ),
            "but isn't 'Pyrus'",
        ),
        (
            changed(
                "new != fact.answer",
                "new == new_answer if fact.question == 'language' else new != fact.answer",
            ),
            "but isn't 'Pyrus'",
        ),
        (changed("new != fact.answer", "group == 'same country' or new != fact.answer"), "wrong"),
        (
            changed(
                "(broken[group], counted[group])",
                "(bool(broken[group]) if group == 'same country' else broken[group], counted[group])",
            ),
            "wrong",
        ),
        (
            changed("old != fact.answer", "(old != fact.answer and fact.question != 'language')"),
            "got wrong before",
        ),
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


@pytest.mark.parametrize("edits", [-1, 0, 1, w25b.KNOWN + 1])
def test_impossible_edit_counts_fail_before_loading_a_model(monkeypatch, edits):
    monkeypatch.setattr(decoders, "load", lambda _: pytest.fail("No model needed"))
    with pytest.raises(ValueError, match=f"between 2 and {w25b.KNOWN}"):
        w25b.experiment(edits=edits)
    with pytest.raises(ValueError, match=f"between 2 and {w25b.KNOWN}"):
        w25b.try_text(w25b.SENTENCES["city"], edits=edits)


@pytest.mark.parametrize(("edits", "seed"), [(3, 0), (2, 1)])
def test_need_enough_known_capitals_for_the_chosen_edits(monkeypatch, edits, seed):
    words = {" France", " Germany", " Paris", " Berlin"}
    model = SimpleNamespace(is_single=words.__contains__)
    monkeypatch.setattr(decoders, "load", lambda _: model)
    monkeypatch.setattr(w25b.Setup, "texts", lambda self, prompts: prompts)
    monkeypatch.setattr(w25b.Setup, "next_words", lambda self, texts: ["Paris", "Berlin"])
    with pytest.raises(ValueError, match="knows 2 capitals"):
        w25b.Setup("GPT-2", edits=edits, seed=seed)


def test_a_matching_capital_can_break_too():
    germany = w25b.Fact("Germany", "capital", "Germany's capital is", "Berlin")
    poland = w25b.Fact("Poland", "capital", "Poland's capital is", "Warsaw")
    language = w25b.Fact("Germany", "language", "Germany's language is", "German")
    facts = [germany, poland, language]
    before = ["Berlin", "Warsaw", "German"]
    after = [["Warsaw", "Paris", "Polish"], ["Berlin", "Berlin", "German"]]
    counts = w25b.side_effects(germany, "Warsaw", facts, before, after[0])
    assert counts["same country"] == (1, 1)
    assert counts["same question"] == (0, 0)
    assert w25b.matching_capitals(facts, ["Warsaw", "Berlin"], after) == [1, 2]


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
    for row in range(2):  # raise one language by 2 logits and everything by 3: it gains 2
        gain = setup.language_gain(row, setup.start)
        if gain is not None:
            assert gain["gain"] == pytest.approx(0, abs=1e-4)
            raised = setup.start + 3
            raised[:, setup.model.token(f" {gain['language']}")] += 2
            again = setup.language_gain(row, raised)
            assert again is not None and again["gain"] == pytest.approx(2, abs=1e-3)


@torch.no_grad()
def test_asking_in_the_edited_sentence_repeats_the_count(model):
    setup = w25b.Setup(model.name, edits=2)
    again = w25_models.asked_in(setup, [setup.template])
    first = w25b.compare(setup, w25b.side_effects)["methods"]
    for method in w25b.METHODS:
        for way in w25b.WAYS:
            found = again[method][setup.template][way]
            assert found["other capitals"] == first[method]["broken"][way]["same question"]
        assert found["new capital"] == first[method]["took hold"]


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
    setup.changes = lambda second_moment: changes
    setup.asked.logits = functools.cache(setup.asked.logits)
    for choice in (broken(), everything, without_the_country):
        result = core.readable({"GPT-2": w25b.compare(setup, choice, moments)})
        text = w25b.summary(result)
        assert "0 of 2, 0 of 2, 0 of 2 broken" in text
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

    tested = min(saved["known"], w25b.KNOWN)
    comparisons = saved["edits"] * (tested - 2)
    assert count(countries, "same question") == (0, comparisons)
    matching = [
        method["right answer is the new one"]["of all words"]
        for method in (plain, course, countries)
    ]
    assert matching[1:] == [[0, saved["edits"]]] * 2
    totals = [
        count(method, "same question", "of all words")[0] + extra
        for method, (extra, _) in zip((plain, course, countries), matching, strict=True)
    ]
    quotes = [
        f"({countries['size']:.1f} against {plain['size']:.1f})",
        f"all {comparisons} other capital answers survive",
        f"We tested {tested} capitals",
        f"{tested - 2} comparisons per edit",
        f"The plain edit breaks {count(plain, 'same question')[0]} of them",
        f"from course text {count(course, 'same question')[0]}",
        "In {} of {} edits the language follows the capital".format(*w25b.own_language(plain)),
        "*Among all words*, the three edits break {}, {} and {} of the {} answers".format(
            *(count(one, "same question", "of all words")[0] for one in (plain, course, countries)),
            comparisons,
        ),
        "the new capital wins {}, {} and {} of 12 times".format(
            *(one["took hold"] for one in (plain, course, countries))
        ),
        "Among all words the plain edit breaks {} of {}".format(*matching[0]),
        "totals become {}, {} and {} of {}".format(*totals, comparisons + saved["edits"]),
        "A zero here gives no bound",
    ]
    assert not [quote for quote in quotes if quote not in text]
    separate = ", ".join("{} of {}".format(*pair) for pair in matching)
    assert f"{separate} broken" in w25b.summary({"GPT-2": saved})
    for method in (plain, course, countries):  # "still gains on the others", in all three edits
        gains = {one["country"]: one["gain"] for one in method["language gain"]}
        followed = {one["country"] for one in became(method) if one["question"] == "language"}
        assert followed < set(gains) and len(gains) == saved["edits"] and min(gains.values()) > 0
    assert count(countries, "same question")[0] == 0
    continents = [one for one in plain["own answers"] if one["question"] == "continent"]
    where, givers = w25b.OTHERS["continent"][1], {v: k for k, v in w25b.CAPITALS.items()}
    same = [one for one in continents if where[givers[one["new capital"]]] == one["before"]]
    assert (
        f"in {len(same)} of {len(continents)} cases, the new capital lies on the same one" in text
    )
    assert became(plain) == became(course) == became(countries)
    assert len(became(plain)) == count(plain, "same country")[0]
    story = {(one["country"], one["new capital"], one["after"]) for one in became(plain)}
    assert ("Italy", "Madrid", "Spanish") in story
    assert countries["size"] == pytest.approx(3 * plain["size"], rel=0.05)
    assert saved["example"]["new"] == "Warsaw"


def test_guide_quotes_the_longer_run(saved):
    models = w25b.core.saved("W25_models")
    text = guide()
    capital, language = "C from the capital question", "C from the language question"
    notebook = models["GPT-2"]["as in the notebook"]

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
    own, rest = w25b.own_language(methods[language]), capitals(methods[language])
    quotes = [
        (
            f"*{w25b.OTHERS['language'][0]}* breaks none of the {own[1]} own languages, and {rest[0]} of "
            f"the {rest[1]} other capital answers (among capitals)"
        ),
    ]
    assert own[0] == 0
    second = models["GPT-2"]["second sentence"]
    ways = [
        capitals(second["methods"][name], "of all words") for name in ("plain", capital, language)
    ]
    comparisons = second["edits"] * (second["known"] - 2)
    assert all(total == comparisons for _, total in ways)
    wins = max(method["took hold"] for method in second["methods"].values())
    first = [languages(runs.values(), capital) for runs in models.values()]
    distinct = [
        len(
            {
                fact["country"]
                for run in runs.values()
                for fact in run["methods"][capital]["own answers"]
                if fact["question"] == "language"
            }
        )
        for runs in models.values()
    ]
    quotes += [
        "Among the listed languages, $C$ from the capital question breaks {} of {} answers "
        "in GPT-2 and {} of {} in "
        "SmolLM2. $C$ from the language question breaks none.".format(*first[0], *first[1]),
        "language checks cover {} distinct countries in GPT-2 and {} in SmolLM2".format(*distinct),
        f"edit directly in *{second['sentence']}*",
        f"{second['known']} countries whose capitals GPT-2 gets right in that sentence",
        f"the new capital wins at most {wins} of {second['edits']} times",
        "the plain edit breaks {} of {} other capital answers, $C$ from the capital question {} "
        "and $C$ from the language question {}".format(*ways[0], ways[1][0], ways[2][0]),
    ]
    assert not [quote for quote in quotes if quote not in text]
    for runs in models.values():
        assert languages(runs.values(), language)[0] == 0
        old, new = (
            set(runs[run]["edited countries"]) for run in ("as in the notebook", "new countries")
        )
        assert len(old) == len(new) == w25b.EDITS and not old & new  # "12 new countries"


def test_guide_quotes_the_other_sentences():
    """The edit protects the other capitals in its own sentence. In another one it doesn't."""
    models, asked = w25b.core.saved("W25_models"), w25b.SENTENCES["city"]
    kind, words = w25b.WAYS
    found = {
        name: runs["as in the notebook"]["asked in other sentences"]
        for name, runs in models.items()
    }
    plain, course, countries = (found["GPT-2"][method][asked] for method in w25b.METHODS)
    broken = countries[words]["other capitals"]
    edits = models["GPT-2"]["as in the notebook"]["edits"]
    assert plain[words]["other capitals"]["counted"] == broken["counted"]
    assert broken["counted"] < countries[kind]["other capitals"]["counted"]
    assert (
        f"the largest edit breaks {broken['broken']} of {broken['counted']} other capital "
        f"answers and the plain edit breaks {plain[words]['other capitals']['broken']}"
    ) in guide()
    assert (
        f"the new capital wins {countries[words]['new capital']} of {edits} times among all "
        f"words and {countries[kind]['new capital']} of {edits} among capitals"
    ) in guide()
    assert f"ask in *{asked}*" in guide()
    printed = w25_models.summary(models)
    for sentence in ("city", "called"):  # the other wording says the same
        rows = [found["GPT-2"][name][w25b.SENTENCES[sentence]][words] for name in w25b.METHODS]
        assert min(row["other capitals"]["broken"] for row in rows) >= 20
        assert rows[2]["new capital"] == 0
        assert found["GPT-2"][w25b.METHODS[2]][w25b.SENTENCES[sentence]][kind]["new capital"] == 7
        small = found["SmolLM2"][w25b.METHODS[2]][w25b.SENTENCES[sentence]][kind]
        assert small["new capital"] == 0
        label = f"{w25b.METHODS[2]}, asked in {w25b.SENTENCES[sentence].format('...')!r}"
        line = next(line for line in printed.splitlines() if label in line)
        assert f"Among all words, the new one wins {rows[2]['new capital']} of {edits}" in line
    assert course[words]["other capitals"]["broken"] > broken["broken"]


def test_the_interval_weighs_every_edit_by_its_facts():
    counts = [(5, 5), (0, 20), (1, 10), (0, 0), (2, 5)]
    found = w25b.average(counts)
    assert (found["broken"], found["counted"]) == (8, 40)
    assert found["mean"] == pytest.approx(8 / 40)  # the mean of the shares would be 0.375
    pairs = torch.tensor([pair for pair in counts if pair[1]], dtype=torch.float64)
    every = torch.cartesian_prod(*[torch.arange(4)] * 4)  # all 256 ways to draw the four edits
    broken, counted = pairs[every].sum(1).T
    ends = (broken / counted).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64))
    assert found["interval"] == pytest.approx(ends.tolist(), abs=0.03)
    assert w25b.average([(0, 0)])["interval"] == [0, 0]


def test_no_interval_where_nothing_broke():
    row = {"broken": 0, "counted": 264, "interval": [0.0, 0.0]}
    assert w25b.share_broken(row) == "0 of 264"
    assert w25b.share_broken(row | {"counted": 0}) == "nothing counted"
    assert "[1, 11]%" in w25b.share_broken(row | {"broken": 15, "interval": [0.01, 0.11]})
    for edits in (2, 12):
        explanation = w25b.after_no_failure(edits)
        assert f"{edits} edits share" in explanation and "no bound for new edits" in explanation


def test_a_small_positive_rate_is_visible(saved):
    figure = w25b.draw({"GPT-2": saved})
    try:
        labels = [text.get_text() for text in figure.axes[0].texts]
        assert "<1%" in labels  # the plain edit breaks 1 of 432 unrelated facts
        assert "0%" in labels  # the third edit breaks 0 of 264 other capital answers
    finally:
        plt.close(figure)
