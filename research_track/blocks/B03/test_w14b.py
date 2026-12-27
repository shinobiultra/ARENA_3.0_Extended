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
        for name, sets in w14b.choices(training).items():
            read = torch.cat(sets)
            assert training[read].all(), "We never read a word that is scored later."
            plurals = w14b.PLURAL[read].double().mean().item()
            assert plurals == {"singular": 0, "plural": 1}.get(name.split()[1], 0.5) or (
                name == w14b.BOTH and plurals == 0.5
            )
    for home in range(8):
        for away in set(range(8)) - {home}:
            assert w14b.third(home, away, 8) not in {home, away}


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
    numbers = set(re.findall(r"\d+(?=%)", re.sub(r"\|.*\|", "", text)))
    assert numbers
    assert not [number for number in numbers if f"{number}%" not in printed]
    first = result["GPT-2"]["example"]
    for value in first["scores"]:
        assert f"scores {value:.1f}".replace("-", "\N{MINUS SIGN}") in text
    assert all(f"*{sentence}*" in text for sentence in first["sentences"])
    slid = result["SmolLM2"]["scores move by"]
    moves = [f"{slid[number]:.1f}".replace("-", "\N{MINUS SIGN}") for number in slid]
    assert "singular scores move by {} on average and plural scores by {}".format(*moves) in text
    even = [result[name]["read"][w14b.BOTH] for name in w14b.MODELS]
    for rules in even:
        assert rules[w14b.AVERAGE]["right"] == pytest.approx(
            rules[w14b.REPAIRED]["right"], abs=5e-3
        )
    both = [w14.percent(rules[w14b.AVERAGE]["right"]) for rules in even]
    assert f"both get {both[0]} in GPT-2 and {both[1]} in SmolLM2" in text


def saved_models() -> dict:
    path = core.HERE / "results" / "W14_models.json"
    return json.loads(path.read_text(encoding="utf-8"))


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
        line("Average of 30 singular words", read(w14b.MANY, w14b.AVERAGE)),
        line("Repaired with 1 singular word", read(w14b.ONE, w14b.REPAIRED)),
        line("Repaired with 30 singular words", read(w14b.MANY, w14b.REPAIRED)),
        line("1 singular word, read in a third sentence", read(w14b.ONE, w14b.CONTROL)),
        line("Placed with labels", lambda repair: ranged(repair[w14b.LABELLED])),
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_guide_quotes_the_swaps_in_the_other_models():
    """W14's first answer says in two sentences what the swaps do there."""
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
    small, large = half.values()
    assert [grids[0]["[noun]"] for grids in half.values()] == [120, 120]
    assert "the noun alone still switches all 120 *near* verbs after half of the blocks" in first
    assert f"and {small[1]['[noun]']} and {large[1]['[noun]']} of the *that* verbs" in first
    assert all(grid["both"] == 120 for grids in half.values() for grid in grids)
    next_word = [grids[0]["near"] for grids in half.values()]
    next_word += [grids[1]["that"] for grids in half.values()]
    assert f"The next word alone never switches more than {max(next_word)} there" in first
    late = models["SmolLM2"]["read after"]["25 of 30"]["lowest AUC"]
    assert (
        f"After 25 of SmolLM2's 30, one pair of sentences loses the ranking itself (AUC {late:.2f})"
        in guide()
    )
    assert w14_models.summary(models)


def w14b_depth(found) -> str:
    """The first depth we read at, half of the blocks."""
    return next(iter(found["read after"]))


def test_figure_draws():
    assert len(w14b.draw(core.saved("W14b")).axes) == 2
