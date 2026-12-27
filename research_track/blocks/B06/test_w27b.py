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
    # The position is the same for all countries, so only the word vectors are left.
    names = w27b.centered(w27b.word_vectors(gpt2)[countries.names])
    assert_close(w27b.centered(states[0]), names, atol=1e-4, rtol=1e-3)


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
    quotes = [
        f"after {smol['blocks run']} of its {smol['of blocks']} blocks",
        f"the J-lens finds {rate(smol[w27b.STATE])} of them",
        f"of SmolLM2's {smol['countries']} capitals",
        f"finds {rate(smol[w27b.NO_LENS])} of SmolLM2's capitals",
        f"> {', '.join(smol['most similar words'])}\n",
        f"the name's vector finds {rate(gpt[w27b.NO_LENS])}",
        f"SmolLM2's vector gets only {rate(smol[w27b.WITH_LENS])}",
        f"still gets {rate(smol[w27b.STATE])}, not {rate(smol[w27b.NO_LENS])}",
        f"the lens finds {rate(alone[1][w27_models.ONE_BLOCK])}",
        table("At the country: the name's vector, no lens", [row[w27b.NO_LENS] for row in alone]),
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
    assert "Budapest" in smol["most similar words"]
    assert rate(at_country[1]["logit lens"]) == "0%", "The logit lens finds no capital."
    assert smol[w27b.OTHER]["percent"] == 0, "The next country's capital is never found."
    assert smol[w27b.NO_LENS]["percent"] > 50, "For most capitals, the name's vector is enough."


def test_the_long_run_agrees_with_the_notebook():
    result, wide = core.saved("W27b"), core.saved("W27_models")
    for name, row in result.items():
        assert wide[name]["countries"] == row["countries"]
        assert row[w27b.STATE] == {
            key: wide[name]["places"][w27b.PLACE]["J-lens"][key] for key in row[w27b.STATE]
        }
        for label in (w27b.WITH_LENS, w27b.NO_LENS):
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

    def no_lens(vectors):
        return torch.zeros(len(vectors), len(words))

    ids = countries.names, countries.capitals
    right, wrong = (
        core.readable(w27b.found(function(no_lens, words, *ids)[1]))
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
