"""Compare W14's second exercise with stock models, wrong answers and its saved results."""

import json
import re
from inspect import getsource
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w14, w14_models, w14b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def load(name):
    try:
        return decoders.load(name)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w14b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_repaired_cutoffs"]


# The exercise


def with_loops(direction, cutoff, home, away, other, new, new_plural):
    def scores(states):
        return [float(state @ direction) for state in states]

    def average(values):
        return sum(values) / len(values)

    here, there, elsewhere = scores(home), scores(away), scores(other)
    slides = [average([b - a for a, b in zip(here, to, strict=True)]) for to in (there, elsewhere)]
    rows = []
    for place in (average(there), *(float(cutoff) + slide for slide in slides)):
        right = {False: [], True: []}
        for score, plural in zip(scores(new), new_plural.tolist(), strict=True):
            right[plural].append(float((score > place) == plural))
        rows.append([average(right[False]), average(right[True])])
    return rows


def with_averaged_states(direction, cutoff, home, away, other, new, new_plural):
    """Moving the average state is the same as averaging the moves."""
    moved = [cutoff + (states.mean(0) - home.mean(0)) @ direction for states in (away, other)]
    places = torch.stack([away.mean(0) @ direction, *moved])
    says_plural = (new @ direction)[:, None] > places
    singular, plural = says_plural[~new_plural], says_plural[new_plural]
    return torch.stack([1 - singular.float().mean(0), plural.float().mean(0)], dim=1)


@pytest.mark.parametrize("answer", [w14b.repaired_cutoffs, with_loops, with_averaged_states])
def test_check_accepts_correct_answers(answer):
    w14b.check(answer)


def wrong(place, choose):
    """The right answer with another cutoff in one row."""

    def answer(direction, cutoff, home, away, other, new, new_plural):
        rows = w14b.repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural)
        here, there, elsewhere = (states @ direction for states in (home, away, other))
        scores = new @ direction
        chosen = choose(cutoff, here, there, elsewhere, scores, new_plural)
        rows[place] = w14b.by_number(scores, new_plural, torch.as_tensor(chosen))
        return rows

    return answer


def says_plural(*inputs):
    rows = w14b.repaired_cutoffs(*inputs)
    return torch.stack([1 - rows[:, 0], rows[:, 1]], dim=1)


def changes_its_input(direction, cutoff, home, away, other, new, new_plural):
    rows = w14b.repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural)
    away -= home
    return rows


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "average again"),
        (lambda *inputs: w14b.repaired_cutoffs(*inputs).flip(1), "first column"),
        (lambda *inputs: w14b.repaired_cutoffs(*inputs).mean(1), "two columns"),
        (says_plural, "Count right answers"),
        (wrong(0, lambda c, h, t, o, s, p: s.mean()), "not the new ones"),
        (wrong(1, lambda c, h, t, o, s, p: c), "leaves the cutoff"),
        (wrong(1, lambda c, h, t, o, s, p: c + (h - t).mean()), "wrong way"),
        (wrong(1, lambda c, h, t, o, s, p: (t - h).mean()), "forgets where the cutoff was"),
        (wrong(1, lambda c, h, t, o, s, p: w14b.halfway(s, p)), "new words' labels"),
        (wrong(1, lambda c, h, t, o, s, p: c + (t - h)[0]), "all k words"),
        (wrong(1, lambda c, h, t, o, s, p: c + (t - h).sum() / (len(h) + 1)), "Row 1"),
        (wrong(2, lambda c, h, t, o, s, p: c + (t - h).mean()), "third sentence"),
        (wrong(2, lambda c, h, t, o, s, p: o.mean()), "not the third average"),
        (wrong(2, lambda c, h, t, o, s, p: c + (t - o).mean()), "starts from home"),
        (changes_its_input, "changed one of its inputs"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w14b.check(mistake)


def test_the_worked_answer_runs_in_a_notebook():
    """The notebooks copy the function into a cell that knows only `torch` and `Tensor`."""
    namespace: dict = {"torch": torch, "Tensor": torch.Tensor}
    exec(getsource(w14b.repaired_cutoffs), namespace)  # noqa: S102
    w14b.check(namespace["repaired_cutoffs"])


# The experiment


def test_the_words_are_dealt_fairly():
    for deal in range(w14b.DEALS):
        training = w14.training_words(deal)
        assert (training[::2] == training[1::2]).all(), "Both forms of a noun stay together."
        choices = w14b.choices(training)
        for name, sets in choices.items():
            read, at_home = (torch.cat(words) for words in zip(*sets, strict=True))
            fitted_on = training[torch.cat([read, at_home])]
            assert not fitted_on.any() if name == w14b.UNSEEN else fitted_on.all()
            reverse = name in (w14b.TWO_PLURALS, w14b.A_SINGULAR)
            assert (w14b.PLURAL[read] == reverse).all(), "Only the reverse reads plurals there."
            if name in w14b.OTHERS:
                assert (read // 2 != at_home // 2).all(), "These are different nouns."
                assert (w14b.PLURAL[at_home] == (name in (w14b.A_PLURAL, w14b.TWO_PLURALS))).all()
                singulars = torch.cat([one for one, _ in choices[w14b.ONE]])
                assert torch.equal(read // 2, singulars // 2), "We try the same nouns each time."
            else:
                assert torch.equal(read, at_home)
    for home in range(8):
        for away in set(range(8)) - {home}:
            assert w14b.third(home, away, 8) not in {home, away}


def test_a_noun_we_read_is_never_scored():
    """That leaves 58 of the 60 new words when we read one of them, and the guide says so."""
    generator, sizes = torch.Generator().manual_seed(0), []
    states = [
        torch.randn(len(w14b.WORDS), 5, dtype=torch.float64, generator=generator) for _ in range(3)
    ]

    def counting(direction, cutoff, home, away, other, new, new_plural):
        sizes.append(len(new))
        return w14b.repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural)

    w14b.compare(counting, states)
    tries = {name: len(sets) for name, sets in w14b.choices(w14.training_words()).items()}
    expected = [
        58 if name == w14b.UNSEEN else 60 for name, many in tries.items() for _ in range(many)
    ]
    assert sizes == expected * (len(sizes) // len(expected))


def test_three_nouns_differ_from_the_first_exercise():
    gone = [one for one, _ in w14.NOUNS if one not in {noun for noun, _ in w14b.NOUNS}]
    assert gone == ["tiger", "crab", "torch"]
    assert len(w14.NOUNS) == len(w14b.NOUNS) == 60
    assert "Three of the 60 nouns, such as *tiger*," in guide()


def test_a_slide_that_cancels_still_has_a_distance():
    """Three sentences lower all scores and three raise them, and the plurals end up closer."""
    plural = torch.tensor([False, True]).repeat(4)
    up = torch.tensor([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])[:, None]
    noise = torch.tensor([0.1, 0.1, 0.1, 0.1, -0.1, -0.1, -0.1, -0.1])
    scores = up + torch.where(plural, 0.5, -1.0) + noise
    found = w14b.slide(torch.cat([up, up - 0.5], dim=1), scores, plural)
    assert found["typical distance"]["singular"] == pytest.approx(2)
    assert found["correlation"] == pytest.approx(1)
    assert found["groups apart"] == pytest.approx(1.5)
    assert found["scatter"] == pytest.approx(0.1 * (4 / 3) ** 0.5)


def test_living_things_and_things_are_told_apart():
    living = {word for word, one in zip(w14b.WORDS, w14b.IS_LIVING, strict=True) if one}
    assert living == {form for noun in w14b.SHARED[0][:30] for form in noun}
    for deal in range(w14b.DEALS):
        sets = w14b.choices(w14.training_words(deal))[w14b.ONE]
        words = [w14b.WORDS[int(k)] for k, _ in sets]
        assert 3 < sum(word in living for word in words) < 7, "We read both kinds."


def test_nouns_are_single_tokens_in_every_model():
    for name in decoders.MODELS:
        model = load(name)
        assert all(model.is_single(f" {word}") for word in w14b.WORDS)


@torch.no_grad()
def test_states_match_the_stock_model():
    model = load("SmolLM2")
    ours = w14b.last_states(model, "river")[:4]
    texts = [w14b.FRAME.format(noun=noun, word="river") for noun in w14b.WORDS[:4]]
    stock = model.model(model.encode(texts), output_hidden_states=True).hidden_states[15][:, -1]
    assert_close(ours.float(), stock, atol=1e-3, rtol=1e-3)


# The guide


def guide() -> str:
    """The second exercise of W14."""
    week = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W14"))
    parts = re.split(r"(?m)^### ", week)
    return " ".join(next(part for part in parts if part.startswith("Second exercise")).split())


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W14b"), guide()
    printed = w14b.summary(result)
    here = text.split("**One limit.**")[0]  # the limit comes from the longer run, tested below
    numbers = set(re.findall(r"\d+(?=%)", re.sub(r"\|.*\|", "", here)))
    assert numbers
    assert not [number for number in numbers if f"{number}%" not in printed]
    first = result["GPT-2"]["example"]
    for value in first["scores"]:
        assert f"scores {value:.1f}".replace("-", "\N{MINUS SIGN}") in text
    assert all(f"*{sentence}*" in text for sentence in first["sentences"])
    slides = [found["slide"] for found in result.values()]
    assert min(slid["correlation"] for slid in slides) > 0.99, (
        "They slide together, says the guide."
    )
    apart = [f"{slid['groups apart']:.1f}" for slid in slides]
    assert "Take the nouns we fitted the probe on." in text
    assert "At home we set those averages 2 apart." in text
    assert (
        "For new nouns in the new sentence, the gap averages {} in GPT-2 and {} in SmolLM2."
    ).format(*apart) in text
    assert slides[1]["scatter"] > 1.3 * slides[0]["scatter"], "The guide says they scatter more."
    one = result["SmolLM2"]["read"][w14b.ONE][w14b.REPAIRED]
    shares = [w14.percent(one[number]) for number in ("singular", "plural")]
    assert (
        "The repaired cutoff gets {} of the singulars right but only {} of the plurals."
    ).format(*shares) in text
    halves = result["SmolLM2"]["one singular word is"]
    living = w14.percent(halves["a living thing"]["plural"])
    objects = w14.percent(halves["a thing"]["plural"])
    assert (
        f"Plural accuracy averaged {living} when the singular word named a living thing "
        f"and {objects} when it named an object."
    ) in text
    best = result["GPT-2"]["read"][w14b.ONE][w14b.REPAIRED]["right"]
    assert f"GPT-2 gets {w14.percent(best)} of the new words right" in text
    reverse = [
        w14.percent(found["read"][read][w14b.REPAIRED]["right"])
        for read in (w14b.TWO_PLURALS, w14b.A_SINGULAR)
        for found in result.values()
    ]
    assert (
        "another plural at home gets {} and {}, and a singular one {} and {}".format(*reverse)
        in text
    )
    unseen = []
    for found in result.values():
        same, another, new = (
            found["read"][read][w14b.REPAIRED]["right"]
            for read in (w14b.ONE, w14b.ANOTHER, w14b.UNSEEN)
        )
        assert another == pytest.approx(same, abs=5e-3), "The guide says it does just as well."
        assert new == pytest.approx(same, abs=1e-2), "The guide says it works as well."
        unseen.append(w14.percent(new))
    assert "A singular noun the probe never saw works as well." in text
    assert "The repair gets {} and {} of the other 58 new words right.".format(*unseen) in text


def saved_models() -> dict:
    path = core.HERE / "results" / "W14_models.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_summaries_distinguish_the_fitted_nouns_from_the_new_ones():
    short, long = core.saved("W14b"), saved_models()
    for printed, repairs in (
        (w14b.summary(short), short.values()),
        (w14_models.summary(long), [found["repair"] for found in long.values()]),
    ):
        for repair in repairs:
            slide = repair["slide"]
            assert (
                f"fitted nouns, correlation of shifts in the two means {slide['correlation']:.3f}"
            ) in printed
            assert f"new nouns in the new sentence, mean gap {slide['groups apart']:.2f}" in printed
        for read in w14b.OTHERS:
            rows = [line for line in printed.splitlines() if line.strip().startswith(read)]
            assert any("moved by the mean score change" in row for row in rows)
            assert all("same words" not in row for row in rows)


def test_the_longer_run_agrees_with_the_notebook():
    longer = saved_models()
    for name, found in core.saved("W14b").items():
        for read, rules in found["read"].items():
            for rule, row in rules.items():
                again = longer[name]["repair"]["read"][read][rule]["right"]
                assert again == pytest.approx(row["right"], abs=2e-3)


def test_guide_quotes_the_three_models():
    models, text = saved_models(), guide()
    order = tuple(models)
    assert order == tuple(decoders.MODELS)

    def ranged(row):
        low, high = (100 * edge for edge in row["interval"])
        return f"{w14.percent(row['right'])} [{low:.0f}, {high:.0f}]"

    def line(label, pick):
        return f"| {label} | " + " | ".join(pick(models[name]["repair"]) for name in order) + " |"

    def read(words, rule):
        return lambda repair: ranged(repair["read"][words][rule])

    quotes = [
        line("The old cutoff", lambda repair: ranged(repair[w14b.FROZEN])),
        line("Repaired with 1 singular word", read(w14b.ONE, w14b.REPAIRED)),
        line("Another singular word at home", read(w14b.ANOTHER, w14b.REPAIRED)),
        line("A plural word at home", read(w14b.A_PLURAL, w14b.REPAIRED)),
        line("Placed with labels", lambda repair: ranged(repair[w14b.LABELLED])),
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_guide_quotes_the_swaps_in_the_other_models():
    """W14's second answer says in one sentence what the swaps do there."""
    models = saved_models()
    start = README.index("## W14")
    first = " ".join(README[start : README.index("### Second exercise", start)].split())
    for found in models.values():
        for grid in found["swaps"]:
            end = {word: list(row.values())[-1] for word, row in grid["switched"].items()}
            assert end["[noun]"] == 0, "After the last block, only the last word can matter."
            assert end[grid["sentence"].split()[-1]] == grid["verbs"]
    half = {
        name: [
            {word: row[w14b_depth(found)] for word, row in grid["switched"].items()}
            for grid in found["swaps"]
        ]
        for name, found in models.items()
        if name != "GPT-2"
    }
    assert [grids[0]["[noun]"] for grids in half.values()] == [120, 120]
    road = " and ".join(str(grids[1]["[noun]"]) for grids in half.values())
    assert (
        "the noun alone still switches all 120 verbs of this sentence after half of the blocks, "
        f"and {road} of the next one"
    ) in first
    assert all(grid["both"] == 120 for grids in half.values() for grid in grids)
    pair = models["SmolLM2"]["read after"]["25 of 30"]["hardest pair"]
    quotes = (
        f"From *{pair['from']}* to *{pair['to']}*",
        f"the AUC is between {min(pair['AUC']):.2f} and {max(pair['AUC']):.2f}",
        f"even the best cutoff gets only {w14.percent(min(pair['best cutoff']))}",
    )
    assert not [quote for quote in quotes if quote not in guide()]
    assert w14_models.summary(models)


def w14b_depth(found) -> str:
    """The first depth we read at, half of the blocks."""
    return next(iter(found["read after"]))


def test_figure_draws():
    assert len(w14b.draw(core.saved("W14b")).axes) == 2
