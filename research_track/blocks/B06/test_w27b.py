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


def one_country_at_a_time(read, words, countries, capitals):
    count, rows = len(countries), []
    average = sum(words[country] for country in countries) / count
    for lens, shift in ((True, 0), (False, 0), (False, 1)):
        row = []
        for i in range(count):
            name = words[countries[i]] - average
            scores = read(name[None])[0] if lens else torch.cosine_similarity(name[None], words)
            wanted = scores[capitals[(i + shift) % count]]
            row.append(int((scores > wanted).sum()))
        rows.append(torch.tensor(row))
    return torch.stack(rows)


def by_sorting(read, words, countries, capitals):
    names = words[countries] - words[countries].mean(0, keepdim=True)
    unit = torch.nn.functional.normalize
    alike = unit(names, dim=1) @ unit(words, dim=1).T
    following = torch.cat([capitals[1:], capitals[:1]])
    rows = []
    for scores, right in ((read(names), capitals), (alike, capitals), (alike, following)):
        wanted = scores[torch.arange(len(right)), right]
        ordered = scores.sort(-1).values.contiguous()
        higher = torch.searchsorted(ordered, wanted[:, None].contiguous(), right=True)[:, 0]
        rows.append(scores.shape[1] - higher)
    return torch.stack(rows)


@pytest.mark.parametrize("answer", [w27b.name_alone, one_country_at_a_time, by_sorting])
def test_check_accepts_correct_answers(answer):
    w27b.check(answer)


def places(scores, right):
    return (scores > scores.gather(1, right[:, None])).sum(1)


def cosines(vectors, words):
    unit = torch.nn.functional.normalize
    return unit(vectors, dim=1) @ unit(words, dim=1).T


def variant(first=None, second=None, third=None, center=True):
    """The right function with one row replaced, or without subtracting the average."""

    def answer(read, words, countries, capitals):
        raw = words[countries]
        names = raw - raw.mean(0) if center else raw
        rows = [
            places(read(names), capitals),
            places(cosines(names, words), capitals),
            places(cosines(names, words), capitals.roll(-1)),
        ]
        for index, change in enumerate((first, second, third)):
            if change:
                rows[index] = change(read, words, raw, names, capitals)
        return torch.stack(rows)

    return answer


def center_after(read, words, raw, names, capitals):
    scores = read(raw)
    return places(scores - scores.mean(0), capitals)


def count_ties(read, words, raw, names, capitals):
    scores = read(names)
    return (scores >= scores.gather(1, capitals[:, None])).sum(1) - 1


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "directions only"),
        (variant(center=False), "before you read them"),
        (variant(first=center_after), "before you read them"),
        (variant(first=count_ties), "same score doesn't count"),
        (variant(first=lambda r, w, raw, n, c: places(r(n), c) + 1), "place 0"),
        (variant(first=lambda r, w, raw, n, c: places(r(raw - w.mean(0)), c)), "whole vocabulary"),
        (
            variant(second=lambda r, w, raw, n, c: places(cosines(raw, w), c)),
            "Without the lens, too",
        ),
        (variant(second=lambda r, w, raw, n, c: places(n @ w.T, c)), "directions only"),
        (variant(third=lambda r, w, raw, n, c: places(cosines(n, w), c.roll(1))), "one before"),
        (variant(third=lambda r, w, raw, n, c: places(r(n), c.roll(-1))), "without the lens"),
        (lambda r, w, n, c: w27b.name_alone(r, w, n, c)[[1, 0, 2]], "with the lens first"),
        (lambda r, w, n, c: w27b.name_alone(r, w, n, c)[:2], "three times"),
        (lambda r, w, n, c: w27b.name_alone(r, w, n, c) / 7, "whole numbers"),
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
    # The position is the same for all countries, so only the word embeddings are left.
    embedding = gpt2.model.transformer.wte.weight[countries.names]
    assert_close(w27b.centered(states[0]), embedding - embedding.mean(0), atol=1e-4, rtol=1e-3)


def test_the_state_gives_the_number_of_the_first_exercise():
    first = core.saved("W27")["places"]["at the country"]
    second = core.saved("W27b")["GPT-2"]
    assert second["countries"] == core.saved("W27")["countries"]
    assert second[w27b.STATE] == first["readers"]["J-lens"]
    assert second["logit lens"] == first["readers"]["logit lens"]


# The guide


def guide(second: bool) -> str:
    """The first or the second exercise of W27, without the bonus."""
    week = re.split(r"(?m)^## ", README)
    week = next(part for part in week if part.startswith("W27")).split("### Bonus")[0]
    return week.split("### Second exercise")[second]


def table(label: str, rows: list[dict]) -> str:
    return f"| {label} | " + " | ".join(w27.percent(row) for row in rows) + " |"


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?=%| points)", text))


def test_guide_quotes_the_saved_result():
    result, wide = core.saved("W27b"), core.saved("W27_models")
    text = guide(second=True)
    gpt, smol = result.values()
    name, embedding = w27b.ONE_BLOCK, w27b.EMBEDDING

    def rate(row):
        return w27.percent(row)

    def alone(label):
        return [row["only the name"][label] for row in wide.values()]

    states = [row["places"]["at the country"]["J-lens"] for row in wide.values()]
    strangers = [
        one[w27b.OTHER]["percent"] for row in result.values() for one in row["name only"].values()
    ]
    gap = w27.points(smol["name only"][name]["minus the state"]).replace("+0", "0")
    gap = gap.replace("-", "\N{MINUS SIGN}")
    quotes = [
        (
            f"for {rate(gpt[w27b.STATE])} of the countries from the state, for "
            f"{rate(gpt['name only'][name])} after one block and for "
            f"{rate(gpt['name only'][embedding])} from the embedding alone"
        ),
        (
            f"the state gets {rate(smol[w27b.STATE])} and the name after one block gets "
            f"{rate(smol['name only'][name])}, a gap of {gap}"
        ),
        f"GPT-2's {rate(gpt['name only'][embedding])} drops to 0%",
        f"the name gets at most {max(strangers):.0f}%",
        f"the embedding gets only {rate(smol['name only'][embedding])}",
        table("The state at the country", states),
        table("Only the name, after one block", alone(name)),
        table("Only the name, embedding", alone(embedding)),
        table("The same, with all blocks averaged", alone(w27_models.WHOLE)),
    ]
    assert not [quote for quote in quotes if quote not in text]
    known = set(re.findall(r"\d+", w27b.summary(result) + w27_models.summary(wide)))
    assert not [number for number in numbers_in(text) if number not in known]


def test_the_long_run_agrees_with_the_notebook():
    result, wide = core.saved("W27b"), core.saved("W27_models")
    for name, row in result.items():
        assert wide[name]["countries"] == row["countries"]
        found = wide[name]["places"]["at the country"]["J-lens"]
        assert found["percent"] == row[w27b.STATE]["percent"]
        for label, cell in row["name only"].items():
            assert wide[name]["only the name"][label]["percent"] == cell["percent"]
    later = wide["GPT-2"]["places"]["one word later"]["J-lens"]["percent"]
    assert later == core.saved("W27")["places"]["one word later"]["readers"]["J-lens"]["percent"]


def test_the_first_answer_quotes_the_long_run():
    wide, text = core.saved("W27_models"), guide(second=False)
    at_country, later = ([row["places"][place] for row in wide.values()] for place in w27.PLACES)
    random = wide["GPT-2"]["one word later, averaged over random tokens"]
    quotes = [
        table("At the country: word embedding", [row["word embedding"] for row in at_country]),
        table("At the country: logit lens", [row["logit lens"] for row in at_country]),
        table("At the country: J-lens", [row["J-lens"] for row in at_country]),
        table("One word later: logit lens", [row["logit lens"] for row in later]),
        table("One word later: J-lens", [row["J-lens"] for row in later]),
        f"random tokens give {' and '.join(w27.percent(row) for row in random)}",
    ]
    assert not [quote for quote in quotes if quote not in text]


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says(gpt2):
    """With the states' average, the lens finds no capital in GPT-2's embeddings."""
    countries, lens = w27b.Countries(gpt2), w27b.Lens(gpt2, w27.LAYER)
    states = countries.states()
    state, embeddings, capitals = states[w27.LAYER], states[0], countries.capitals

    def read(vectors):
        """Skip what the guide doesn't quote: the lens takes a while."""
        if torch.equal(vectors, w27b.centered(state)):
            return torch.zeros(len(vectors), 50257)
        return lens(vectors)

    places = broken()(read, state, embeddings, capitals)
    assert w27.percent(w27b.found(places[1])) == "0%"


def test_the_figures_draw():
    assert w27b.draw(core.saved("W27b")).axes
    assert w27_models.draw(core.saved("W27_models")).axes
