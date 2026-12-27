"""Test W28's counting rules, its split of the countries, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_core as core
from . import push, w28

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w28.BROKEN), namespace)  # noqa: S102
    return namespace["broken_recall"]


# The exercise


def best_rank_first(ranks, k, chosen_layer=None):
    best = ranks.min(0).values if chosen_layer is None else ranks[chosen_layer]
    return (best <= k - 1).double().mean()


def in_plain_python(ranks, k, chosen_layer=None):
    rows = ranks.tolist() if chosen_layer is None else [ranks[chosen_layer].tolist()]
    return sum(any(rank < k for rank in country) for country in zip(*rows, strict=True)) / len(
        rows[0]
    )


@pytest.mark.parametrize("answer", [w28.recall, best_rank_first, in_plain_python])
def test_check_accepts_correct_answers(answer):
    w28.check(answer)


def counted(choose):
    """A `recall` that turns hits `[layer, country]` and the chosen layer into an answer."""
    return lambda ranks, k, layer=None: choose(ranks < k, layer).float().mean()


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "even if another layer does better"),
        (counted(lambda hits, layer: hits[layer] if layer else hits.any(0)), "chosen_layer is"),
        (lambda ranks, k, layer=None: w28.recall(ranks, 3, layer), "the `k` you are given"),
        (lambda ranks, k, layer=None: w28.recall(ranks, 10, layer), "the `k` you are given"),
        (
            lambda ranks, k, layer=None: w28.recall(
                ranks[:k] if layer is None else ranks, k, layer
            ),
            "words, not layers",
        ),
        (lambda ranks, k, layer=0: w28.recall(ranks, k, layer or 0), "chosen_layer=None"),
        (lambda ranks, k, layer=None: w28.recall(ranks, k + 1, layer), "ranks 0, 1 and 2"),
        (counted(lambda hits, layer: hits if layer is None else hits[layer]), "once per layer"),
        (
            counted(lambda hits, layer: hits[1 if layer is None else layer]),
            "each country use its own best layer",
        ),
        (
            counted(lambda hits, layer: hits.all(0) if layer is None else hits[layer]),
            "one good layer is enough",
        ),
        (
            lambda ranks, k, layer=None: w28.recall(
                ranks[:4] if layer is None else ranks, k, layer
            ),
            "the share is",
        ),
        (lambda ranks, k, layer=None: w28.recall(ranks, min(k, 10), layer), "the share is"),
        (lambda ranks, k, layer=None: 7 * w28.recall(ranks, k, layer), "not a count"),
        (lambda ranks, k, layer=None: (ranks < k).any(0), "one number"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w28.check(mistake)


# The rules


def pretend(monkeypatch, ranks):
    """Score made-up ranks instead of GPT-2's."""
    table = {("made up", "only the capitals", half): ranks for half in (0, 1)}
    monkeypatch.setattr(w28, "all_ranks", lambda: table)


def score(best_layer):
    return w28.score(w28.recall, "made up", "only the capitals", best_layer)


def test_pure_luck_reaches_the_two_rates_in_the_guide(monkeypatch):
    count, generator = len(push.CAPITALS), torch.Generator().manual_seed(0)
    pretend(monkeypatch, torch.randint(count, (400, len(w28.LAYERS), count), generator=generator))
    chance = core.saved("W28")["chance"]
    assert score(best_layer=False)["percent"] == pytest.approx(chance["one layer"], abs=1)
    assert score(best_layer=True)["percent"] == pytest.approx(chance["best of all layers"], abs=1)


def test_the_layer_is_chosen_without_the_countries_we_score(monkeypatch):
    first, second = w28.halves()
    assert sorted([*first.tolist(), *second.tolist()]) == list(range(len(push.CAPITALS)))
    ranks = torch.full((1, len(w28.LAYERS), len(push.CAPITALS)), 40)
    ranks[0, 3, first] = 0  # the first half does best at row 3, the second half at row 5
    ranks[0, 5, second] = 0
    pretend(monkeypatch, ranks)
    result = score(best_layer=False)
    assert result["chosen layers"] == [w28.LAYERS[3], w28.LAYERS[5]]
    assert result["percent"] == 0
    assert score(best_layer=True)["percent"] == 100


def test_last_limits_country_specific_choices_and_the_scoring_callback(monkeypatch):
    ranks = torch.full((1, len(w28.LAYERS), len(push.CAPITALS)), 40)
    ranks[0, -1] = 0  # Only the very last layer would recover any capital.
    pretend(monkeypatch, ranks)
    assert score(best_layer=True)["percent"] == 100
    for fn, best in ((w28.recall, True), (w28.recall, False), (broken(), False)):
        early = w28.score(fn, "made up", "only the capitals", best_layer=best, last=w28.EARLY)
        assert early["percent"] == 0


def test_paired_gap_uses_the_same_early_layers_as_the_two_scores(monkeypatch):
    ranks = torch.full((1, len(w28.LAYERS), len(push.CAPITALS)), 40)
    table = {("logit lens", "all words", h): ranks.clone() for h in (0, 1)}
    ranks[0, -1] = 0
    table |= {("J-lens", "all words", h): ranks for h in (0, 1)}
    monkeypatch.setattr(w28, "all_ranks", lambda: table)
    layers = dict.fromkeys(("logit lens", "J-lens"), [w28.FIXED_LAYER] * 2)
    assert w28.paired_gap(broken(), layers)["points"] == 100
    assert w28.paired_gap(broken(), layers, last=w28.EARLY)["points"] == 0


def test_broken_best_layer_per_half_is_not_a_paired_score(monkeypatch):
    ranks = torch.full((1, len(w28.LAYERS), len(push.CAPITALS)), 40)
    table = {("logit lens", "all words", h): ranks.clone() for h in (0, 1)}
    # Within either half, 12 of 23 countries hit at layer 2, the other 11 at layer 3.
    for half in w28.halves():
        ranks[0, 0, half[::2]] = 0
        ranks[0, 1, half[1::2]] = 0
    table |= {("J-lens", "all words", h): ranks for h in (0, 1)}
    monkeypatch.setattr(w28, "all_ranks", lambda: table)
    layers = {reader: [2, 2] for reader in ("logit lens", "J-lens")}
    fixed = w28.paired_gap(w28.recall, layers)
    wrong = w28.paired_gap(broken(), layers)
    assert fixed["points"] == pytest.approx(100 * 12 / 23)
    assert fixed["interval"] is not None
    assert wrong["points"] == pytest.approx(fixed["points"])  # not 23 hits out of 23
    assert wrong["interval"] is None
    result = core.saved("W28")
    result["early layers"]["J-lens minus logit lens"] = wrong
    assert "+52 points (no paired interval" in w28.summary(result)


def test_the_gap_between_the_lenses_uses_the_given_recall(monkeypatch):
    ranks = torch.full((1, len(w28.LAYERS), len(push.CAPITALS)), 40)
    table = {("logit lens", "all words", half): ranks for half in (0, 1)}
    table |= {("J-lens", "all words", half): torch.zeros_like(ranks) for half in (0, 1)}
    monkeypatch.setattr(w28, "all_ranks", lambda: table)
    layers = dict.fromkeys(("logit lens", "J-lens"), [w28.FIXED_LAYER] * 2)
    assert w28.paired_gap(w28.recall, layers)["points"] == 100
    assert w28.paired_gap(lambda ranks, k, layer: 1.0, layers)["points"] == 0


# The guide


def guide() -> str:
    """The W28 section, without the badge-model study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W28"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W28")
    text, printed = guide(), w28.summary(result)
    strict, loose = w28.STRICT, f"only the capitals, {w28.BEST}"
    masked = f"only the capitals, {w28.IN_ADVANCE}"
    ten = result["scores"]["top 10"]
    layers = {
        reader: [w28.percent(row["percent"]) for row in rows]
        for reader, rows in result["by layer"].items()
    }
    after = result["layers"].index

    def rate(rule, reader):
        return w28.percent(ten[rule][reader]["percent"])

    def gap(name):
        row = result["J-lens minus logit lens"][name]
        low, high = (f"{end:+.0f}" for end in row["interval"])
        return f"{row['points']:+.0f} points [{low}, {high}]".replace("+0", "0")

    low, high = ten[loose]["random matrix"]["lowest and highest draw"]
    chance = {name: w28.percent(value) for name, value in result["chance"].items()}
    hungary = result["examples"]["Hungary"]
    lead = [
        lens["percent"] - logit["percent"]
        for lens, logit in zip(*reversed(result["by layer"].values()), strict=True)
    ]
    quotes = [
        ", ".join(hungary["only the capitals"]),
        f"after {['no', 'one', 'two', 'three', 'four'][hungary['best layer']]} blocks",
        f"scores {rate(strict, 'random matrix')} under the first rule",
        f"{rate(masked, 'random matrix')} under the second",
        f"{rate(loose, 'random matrix')} under the third",
        f"The lowest gets {w28.percent(low)} and the highest {w28.percent(high)}",
        f"is {chance['one layer']}",
        f"= {chance['best of all layers']}",
        f"{rate(strict, 'logit lens')} and {rate(strict, 'J-lens')}",
        f"{layers['J-lens'][after(4)]} against {layers['logit lens'][after(4)]}",
        f"{layers['J-lens'][after(10)]} against {layers['logit lens'][after(10)]}",
        gap("both at layer 4"),
        gap("each at the layer chosen in advance"),
    ]
    assert not [quote for quote in quotes if quote not in text]
    later = core.saved("W27")["places"]["one word later"]["readers"]
    plus = "in W27, {} against {}".format(
        *(w28.percent(later[reader]["percent"]) for reader in ("J-lens", "logit lens"))
    )
    assert plus in text
    before_the_mistake = text.split("**Break it.**")[0].replace(plus, "")
    numbers = set(re.findall(r"\d+(?=%| points)", before_the_mistake))
    assert not [number for number in numbers if number not in printed]
    # The second exercise asks for each lens's luck, so this printout must not give it away.
    assert "other country's capital" not in printed
    # What the guide says in words.
    assert lead.index(max(lead)) == after(4)
    for reader in ("logit lens", "J-lens"):
        assert rate(loose, reader) == "100%"
        assert ten[strict][reader]["chosen layers"] == [10, 10]


@pytest.fixture
def without_pushes(monkeypatch):
    """Skip the slow J-lens and let it repeat the logit lens. The random matrices stay real."""
    try:
        core.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    monkeypatch.setattr(push, "push_all", lambda push, run, states, vectors: vectors)
    caches = w28.readings, w28.all_ranks
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def test_the_mistake_does_what_the_guide_says(without_pushes):
    result = core.readable(w28.experiment(recall=broken()))
    masked = result["scores"]["top 10"][f"only the capitals, {w28.IN_ADVANCE}"]
    right = core.saved("W28")["scores"]["top 10"][f"only the capitals, {w28.IN_ADVANCE}"]
    before, now = (w28.percent(row["random matrix"]["percent"]) for row in (right, masked))
    assert f"from {before} to {now}" in guide()
    for rows in result["by layer"].values():
        assert len({row["percent"] for row in rows}) == 1  # both lines in the figure are flat
    assert w28.draw(result).axes
