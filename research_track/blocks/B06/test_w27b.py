"""Check W27's second exercise against wrong answers, W27 itself and its saved results."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, push, w27, w27_models, w27b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def gpt2():
    try:
        return decoders.load("GPT-2")
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w27b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_name_alone"]


# The exercise


def one_country_at_a_time(words, countries, capitals):
    count, rows = len(countries), []
    average = sum(words[country] for country in countries) / count
    for shift in (0, 1):
        row = []
        for i in range(count):
            scores = torch.cosine_similarity((words[countries[i]] - average)[None], words)
            row.append(int((scores > scores[capitals[(i + shift) % count]]).sum()))
        rows.append(torch.tensor(row))
    return torch.stack(rows)


def by_sorting(words, countries, capitals):
    names = words[countries] - words[countries].mean(0, keepdim=True)
    order = cosines(names, words).argsort(dim=-1, descending=True)
    following = torch.cat([capitals[1:], capitals[:1]])
    return torch.stack(
        [(order == right[:, None]).int().argmax(1) for right in (capitals, following)]
    )


def by_sorting_twice(words, countries, capitals):
    alike = cosines(words[countries] - words[countries].mean(0), words)
    place = alike.argsort(dim=-1, descending=True).argsort(dim=-1)
    rows = torch.arange(len(countries))
    return torch.stack([place[rows, capitals], place[rows, capitals.roll(-1)]])


def by_first_tied_position(words, countries, capitals):
    scores = cosines(words[countries] - words[countries].mean(0), words)
    targets = torch.stack([capitals, capitals.roll(-1)], dim=1)
    ordered = (-scores).sort(dim=1).values
    return torch.searchsorted(ordered, -scores.gather(1, targets), side="left").T


@pytest.mark.parametrize("answer", [w27b.name_alone, one_country_at_a_time, by_first_tied_position])
def test_check_accepts_correct_answers(answer):
    w27b.check(answer)


def test_ties_count_neither_the_word_itself_nor_other_words_in_the_same_direction():
    words = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0], [-2.0, 0.0]])
    countries, capitals = torch.tensor([0, 1]), torch.tensor([2, 3])
    assert w27b.name_alone(words, countries, capitals).tolist() == [[0, 0], [2, 2]]


def places(scores, right):
    return (scores > scores.gather(1, right[:, None])).sum(1)


def cosines(vectors, words):
    unit = torch.nn.functional.normalize
    return unit(vectors, dim=1) @ unit(words, dim=1).T


def variant(first=None, second=None):
    """The right function with one row replaced."""

    def answer(words, countries, capitals):
        raw = words[countries]
        names = raw - raw.mean(0)
        rows = [
            places(cosines(names, words), capitals),
            places(cosines(names, words), capitals.roll(-1)),
        ]
        for index, change in enumerate((first, second)):
            if change:
                rows[index] = change(words, raw, names, capitals)
        return torch.stack(rows)

    return answer


def without_the_country(words, countries, capitals):
    alike = cosines(words[countries] - words[countries].mean(0), words)
    alike[torch.arange(len(countries)), countries] = -2
    return torch.stack([places(alike, capitals), places(alike, capitals.roll(-1))])


def distinct_scores_above_next_capital(words, raw, names, capitals):
    pairs = zip(cosines(names, words), capitals.roll(-1), strict=True)
    return torch.stack([(scores.unique() > scores[target]).sum() for scores, target in pairs])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "long ones win"),
        (by_sorting, "ties"),
        (by_sorting_twice, "ties"),
        (variant(second=distinct_scores_above_next_capital), "ties"),
        (variant(first=lambda w, raw, n, c: places(cosines(raw, w), c)), "Subtract their average"),
        (variant(first=lambda w, raw, n, c: places(raw @ w.T, c)), "Subtract their average"),
        (variant(first=lambda w, raw, n, c: places(cosines(n, w), c) + 1), "place 0"),
        (
            variant(first=lambda w, raw, n, c: places(cosines(raw - w.mean(0), w), c)),
            "whole vocabulary",
        ),
        (
            variant(first=lambda w, raw, n, c: places(cosines(n, w - w.mean(0)), c)),
            "Only the countries lose",
        ),
        (
            variant(first=lambda w, raw, n, c: places(cosines(n, w - raw.mean(0)), c)),
            "Only the countries lose",
        ),
        (without_the_country, "the country's own included"),
        (variant(first=lambda w, raw, n, c: places(-cosines(n, w), c)), "agrees better"),
        (variant(second=lambda w, raw, n, c: places(cosines(n, w), c.roll(1))), "one before"),
        (variant(second=lambda w, raw, n, c: places(n @ w.T, c.roll(-1))), "repeat the first row"),
        (lambda w, n, c: w27b.name_alone(w, n, c)[[1, 0]], "control second"),
        (lambda w, n, c: w27b.name_alone(w, n, c)[:1], "twice"),
        (lambda w, n, c: w27b.name_alone(w, n, c) / 7, "whole numbers"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w27b.check(mistake)


# The experiment


@torch.no_grad()
def test_the_lens_agrees_with_the_one_of_the_first_exercise(gpt2):
    lens = w27b.Lens(gpt2, w27.LAYER)
    run, words = push.remaining_blocks(push.tokens_of(push.TEXTS), w27.LAYER)
    assert_close(lens.words, words, atol=1e-3, rtol=1e-3)
    vectors = torch.randn(2, core.WIDTH, generator=torch.Generator().manual_seed(0))
    expected = push.push_all(w27.push_forward, run, words, vectors)
    assert_close(lens.push(vectors), expected, atol=1e-3, rtol=1e-3)


@torch.no_grad()
def test_after_one_block_a_country_has_only_read_the_words_before_it(gpt2):
    """The name-only vectors come from *In Hungary*, and no later block or word is in them."""
    countries = w27b.Countries(gpt2)
    states = countries.states()
    stock = gpt2.model(
        gpt2.encode([w27b.SENTENCE.format("Hungary")]), output_hidden_states=True
    ).hidden_states
    row = list(countries.pairs).index("Hungary")
    assert_close(states[1, row], stock[1][0, -1], atol=1e-3, rtol=1e-3)
    # The position is the same for all countries, so only the word vectors are left.
    names = w27b.centered(w27b.word_vectors(gpt2)[countries.names])
    assert_close(w27b.centered(states[0]), names, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("words_too", [False, True])
def test_a_lens_scored_by_cosine_ranks_like_a_cosine(words_too):
    generator = torch.Generator().manual_seed(0)
    lengths = 3 * torch.rand(50, 1, generator=generator)
    words, states = lengths * torch.randn(50, 6, generator=generator), torch.randn(4, 6)
    against = words - words.mean(0) if words_too else words
    wanted = torch.stack([torch.cosine_similarity(state[None], against) for state in states])
    scores = w27b.by_cosine(states @ words.T, words, words_too)
    assert torch.equal(scores.argsort(1), wanted.argsort(1))
    assert not torch.equal(scores.argsort(1), (states @ words.T).argsort(1))


def test_one_word_later_the_names_vector_is_the_same_for_all(gpt2):
    """That is why the guide says that it can't find anything there."""
    later = gpt2.encode([w27.PLACES["one word later"].format(name) for name in push.CAPITALS])
    assert len(later[:, -1].unique()) == 1


# The guide


def guide(second: bool) -> str:
    """The first or the second exercise of W27, without the bonus."""
    week = re.split(r"(?m)^## ", README)
    week = next(part for part in week if part.startswith("W27")).split("### Bonus")[0]
    return week.split("### Second exercise")[second]


def table(label: str, rows: list[dict]) -> str:
    return f"| {label} | " + " | ".join(w27.percent(row) for row in rows) + " |"


def test_guide_quotes_the_saved_result():
    result, wide, text = core.saved("W27b"), core.saved("W27_models"), guide(second=True)
    gpt, smol = result.values()
    rate = w27.percent
    at_country, later = ([row["places"][place] for row in wide.values()] for place in w27.PLACES)
    alone = [row["only the name"] for row in wide.values()]
    first = core.saved("W27")["places"][w27b.PLACE]["readers"]["word embedding"]
    quotes = [
        f"after {smol['blocks run']} of its {smol['of blocks']} blocks",
        f"the J-lens finds {rate(smol[w27b.STATE])} of them",
        f"finds {rate(smol[w27b.NO_LENS])} of SmolLM2's capitals",
        f"> {', '.join(smol['most similar words'])}\n",
        f"and it finds {rate(smol[w27b.WITH_LENS])} of the capitals",
        f"{rate(smol[w27b.STATE])} of its {smol['countries']} capitals like the state",
        f"{rate(smol[w27b.WITH_LENS])} like the first control",
        f"word embedding found {rate(first)} of the capitals in GPT-2",
        f"So the {rate(smol[w27b.WITH_LENS])} said little about the name",
        f"In GPT-2 it works, with {rate(gpt[w27b.WITH_LENS])} of capitals",
        f"{rate(gpt[w27b.OWN_NAME][w27b.WITH_LENS])} of the countries' own names",
        f"for only {rate(smol[w27b.OWN_NAME][w27b.WITH_LENS])} of the countries",
        f"it's {rate(smol[w27b.STATE_BY_COSINE])} against {rate(smol[w27b.NO_LENS])}",
        f"it's {rate(smol[w27b.STATE_WORDS_TOO])} against {rate(smol[w27b.WORDS_TOO])}, two countries",
        f"the lens finds {rate(alone[1][w27_models.ONE_BLOCK])} (longer run below)",
        table(
            "At the country: the name's vector, logit lens",
            [row[w27_models.LOGIT] for row in alone],
        ),
        table("At the country: J-lens", [row["J-lens"] for row in at_country]),
        table("One word later: logit lens", [row["logit lens"] for row in later]),
        table("One word later: J-lens", [row["J-lens"] for row in later]),
        "first for {:.0f}%, {:.0f}% and {:.0f}% of the countries".format(
            *(row["J-lens"][w27_models.ONLY_CAPITALS] for row in later)
        ),
        "logit lens for {:.0f}%, {:.0f}% and {:.0f}%".format(
            *(row["logit lens"][w27_models.ONLY_CAPITALS] for row in later)
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    lead = smol[w27b.STATE_WORDS_TOO]["percent"] - smol[w27b.WORDS_TOO]["percent"]
    assert lead * smol["countries"] / 100 == pytest.approx(2, abs=0.01)
    assert "Budapest" in smol["most similar words"]
    assert rate(at_country[1]["logit lens"]) == "0%", "The logit lens finds no capital."
    assert smol[w27b.OWN_NAME][w27b.STATE]["percent"] == 100, "Always in the top ten."
    for row in (gpt, smol):
        assert row["only the capitals compete, without a lens"]["percent"] == 100
    for row in alone[1:]:  # "hardly reads one": far better than chance, and far from good
        assert 5 < row[w27b.WITH_LENS][w27_models.ONLY_CAPITALS] < 50
    assert smol[w27b.OTHER]["percent"] == 0, "The next country's capital is never found."
    assert smol[w27b.NO_LENS]["percent"] > 50, "For most capitals, the name's vector is enough."


def test_the_long_run_agrees_with_the_notebook():
    result, wide = core.saved("W27b"), core.saved("W27_models")
    for name, row in result.items():
        assert wide[name]["countries"] == row["countries"]
        assert row[w27b.STATE] == {
            key: wide[name]["places"][w27b.PLACE]["J-lens"][key] for key in row[w27b.STATE]
        }
        state = wide[name]["places"][w27b.PLACE]
        for label in (w27b.STATE_BY_COSINE, w27b.STATE_WORDS_TOO):
            assert row[label] == state[label]
        for label in (w27b.WITH_LENS, w27b.NO_LENS, w27b.WORDS_TOO):
            assert wide[name]["only the name"][label]["percent"] == row[label]["percent"]
    first = core.saved("W27")["places"]
    for place, readers in wide["GPT-2"]["places"].items():
        for reader in ("logit lens", "J-lens"):
            assert readers[reader]["percent"] == first[place]["readers"][reader]["percent"]


@pytest.mark.parametrize("name", w27b.MODELS)
@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(name):
    """Without the lengths, some long vectors win. The lens isn't needed for this."""
    try:
        model = decoders.load(name)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")
    countries, words = w27b.Countries(model), w27b.word_vectors(model)

    ids = countries.names, countries.capitals
    right, wrong = (
        core.readable(w27b.found(function(words, *ids)[0]))
        for function in (w27b.name_alone, broken())
    )
    saved = core.saved("W27b")[name][w27b.NO_LENS]
    assert right == saved
    text = guide(second=True).split("**Break it.**")[1]
    assert f"from {w27.percent(right)} to {w27.percent(wrong)}" in text
    if name == "SmolLM2":
        row = list(countries.pairs).index("Hungary")
        dots = w27b.centered(words[countries.names])[row] @ words.T
        best = {word.strip() for word in model.words(dots.topk(10).indices)}
        named = re.findall(r"\*([a-z]+)\*", text.split("best words now include")[1])
        assert len(named) == 3 and set(named) <= best


def test_the_figures_draw():
    assert w27b.draw(core.saved("W27b")).axes
    assert w27_models.draw(core.saved("W27_models")).axes
