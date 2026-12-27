"""Compare the dictionaries with sae_lens, and W18 with wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import torch.nn.functional as F
from torch.testing import assert_close

from . import course_text, w18, w18_layers, w18_table
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch, "w18": w18}
    exec(dedent(w18.BROKEN), namespace)  # noqa: S102
    return namespace["broken_shares"]


# The dictionaries


@pytest.fixture(scope="module")
def stock():
    """The library's own state after 8 blocks, before we remove the mean of each state."""
    try:
        _, model = core.load()
        tokens = course_text.windows(6)
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    with torch.no_grad():
        return model(tokens, output_hidden_states=True).hidden_states[8][:, 1:].flatten(0, 1)


def load(width):
    try:
        return dictionaries.dictionary(width)
    except OSError:
        pytest.skip("The dictionaries are not in the local cache")


@torch.no_grad()
def test_states_match_stock_gpt2(stock):
    assert_close(course_text.states(6), dictionaries.centered(stock), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("width", "release", "name"),
    [
        ("other run", "gpt2-small-res-jb", "blocks.8.hook_resid_pre"),
        (24576, "gpt2-small-res-jb-feature-splitting", "blocks.8.hook_resid_pre_24576"),
    ],
)
@torch.no_grad()
def test_loader_matches_sae_lens(stock, monkeypatch, width, release, name):
    sae_lens = pytest.importorskip("sae_lens")
    ours = load(width)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    loaded = sae_lens.SAE.from_pretrained(release, name, device="cpu")
    theirs = loaded[0] if isinstance(loaded, tuple) else loaded
    states = dictionaries.centered(stock)
    codes = ours.encode(states)
    assert_close(codes, theirs.encode(states), atol=2e-3, rtol=1e-3)
    assert_close(ours.decode(codes), theirs(states), atol=2e-3, rtol=1e-3)


@torch.no_grad()
def test_the_copy_is_bad_without_centering(stock):
    """Without centering, more features fire on a word and the copy misses twice as much. (Average
    over the start token as well and the count explodes: 24,000 features fire on that one alone.)"""
    dictionary = load(24576)

    def fired_and_missed(states):
        codes = dictionary.encode(states)
        missed = (dictionary.decode(codes) - states).pow(2).sum()
        return (codes > 0).sum(1).float().mean(), missed / (states - states.mean(0)).pow(2).sum()

    fired, missed = fired_and_missed(dictionaries.centered(stock))
    raw_fired, raw_missed = fired_and_missed(stock)
    assert 40 < fired < 55 and 65 < raw_fired < 80
    assert raw_missed > 1.8 * missed


# The exercise


def right(*args):
    return w18.shares(*args)


def one_at_a_time(ours, theirs, fired, cutoff):
    twin = []
    for index, vector in enumerate(ours):
        partner = int((theirs @ vector).argmax())
        back = int((ours @ theirs[partner]).argmax())
        twin.append(back == index and float(theirs[partner] @ vector) > cutoff)
    twin = torch.tensor(twin)
    return [twin, twin.double().mean(), fired[twin].sum() / fired.sum()]


def in_slices(ours, theirs, fired, cutoff):
    found, _ = w18.match(ours, theirs)
    twin = found.mutual & (found.cosine > cutoff)
    return twin, twin.float().mean(), (fired.double() / fired.sum())[twin].sum()


@pytest.mark.parametrize("answer", [w18.shares, one_at_a_time, in_slices])
def test_check_accepts_correct_answers(answer):
    w18.check(answer)


def test_check_accepts_equal_feature_and_firing_shares():
    ours, theirs, fired = w18.small_runs(0, (14, 14))
    w18.check_with(right, (ours, theirs, torch.ones_like(fired)), 0.55)


def variant(twins=None, features=None, firings=None):
    """The right answer with one step replaced."""

    def answer(ours, theirs, fired, cutoff):
        cosine = ours @ theirs.T
        best, partner = cosine.max(1)
        mutual = cosine.argmax(0)[partner] == torch.arange(len(ours))
        twin = twins(cosine, best, mutual, cutoff) if twins else (best > cutoff) & mutual
        return (
            twin,
            features(twin) if features else twin.float().mean(),
            firings(twin, fired) if firings else fired[twin].sum() / fired.sum(),
        )

    return answer


def without_silent_features(ours, theirs, fired, cutoff):
    twin, _, firings = right(ours, theirs, fired, cutoff)
    return twin, twin[fired > 0].float().mean(), firings


def silent_features_have_no_twin(ours, theirs, fired, cutoff):
    twin = right(ours, theirs, fired, cutoff)[0] & (fired > 0)
    return twin, twin.float().mean(), fired[twin].sum() / fired.sum()


def mutual_within_each_block(ours, theirs, fired, cutoff):
    blocks = []
    for rows in ours.split(512):
        cosine = rows @ theirs.T
        best, partner = cosine.max(1)
        back = cosine.argmax(0)[partner]
        blocks.append((best > cutoff) & (back == torch.arange(len(rows))))
    twin = torch.cat(blocks)
    return twin, twin.float().mean(), fired[twin].sum() / fired.sum()


def changes_its_input(ours, theirs, fired, cutoff):
    answer = right(ours, theirs, fired, cutoff)
    fired *= answer[0]
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "`cutoff` that you're given"),
        (mutual_within_each_block, "across all blocks"),
        (lambda ours, theirs, fired, _: right(ours, theirs, fired, 0.9), "`cutoff`"),
        (variant(lambda cosine, best, mutual, cutoff: best > cutoff), "share one best match"),
        (variant(lambda cosine, best, mutual, cutoff: mutual), "poor one"),
        (
            variant(lambda cosine, best, mutual, cutoff: (cosine.abs() > cutoff).any(1) & mutual),
            "opposite direction|Some twins are off",
        ),
        (lambda *args: [right(*args)[index] for index in (0, 2, 1)], "features first"),
        (variant(features=lambda twin: twin.sum()), "number of features"),
        (variant(lambda cosine, best, mutual, cutoff: (best >= cutoff) & mutual), "exactly"),
        (without_silent_features, "also those that never fire"),
        (silent_features_have_no_twin, "can have a twin too"),
        (variant(firings=lambda twin, fired: twin.float().mean()), "counts 100 times"),
        (variant(firings=lambda twin, fired: (fired * twin).float().mean()), "Of all firings"),
        (
            variant(firings=lambda twin, fired: fired[twin].float().mean() / fired.sum()),
            "Of all firings",
        ),
        (lambda *args: (right(*args)[0].float(), *right(*args)[1:]), "true or false"),
        (lambda *args: right(*args)[1:], "three things"),
        (changes_its_input, "changed one of its inputs"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w18.check(mistake)


# The experiment


def test_broken_shares_changes_only_the_cutoff():
    ours, theirs, fired = w18.small_runs(1, (4097, 41))
    # Compare with a dense calculation at the original seeded random cutoff.
    random = torch.randn(theirs.shape, generator=torch.Generator().manual_seed(0))
    cutoff = (ours[:1000] @ F.normalize(random, dim=1).T).max().item()
    expected = right(ours, theirs, fired, cutoff)
    assert not expected[0].equal(right(ours, theirs, fired, w18.CUTOFF)[0])
    assert_close(broken()(ours, theirs, fired, w18.CUTOFF), expected)


def test_slices_find_the_same_matches():
    ours, theirs, _ = w18.small_runs(3, (21, 34))
    forward, backward = w18.match(ours, theirs)
    cosine = ours @ theirs.T
    for found, table in ((forward, cosine), (backward, cosine.T)):
        assert_close(found.cosine, table.amax(1))
        assert found.partner.equal(table.argmax(1))
        assert found.mutual.equal(table.argmax(0)[found.partner] == torch.arange(len(table)))


def test_nearest_neighbor_skips_the_feature_itself():
    vectors = torch.eye(4)[[0, 1, 2]] + 0.5 * torch.eye(4)[[1, 2, 3]]
    vectors /= vectors.norm(dim=1, keepdim=True)
    found = w18_table.nearest_neighbor(vectors, torch.tensor([2, 0]))
    assert_close(found, torch.tensor([0.4, 0.4]))


def test_matching_by_activity_finds_a_shuffled_copy():
    generator = torch.Generator().manual_seed(0)
    states = torch.rand(2000, 40, generator=generator)
    states *= torch.rand(2000, 40, generator=generator) < 0.2
    shuffled, axis = torch.randperm(40, generator=generator), torch.eye(40)

    def run(read):
        return dictionaries.Dictionary(read, torch.zeros(40), read, torch.zeros(40))

    pair = w18_table.Pair(run(axis), run(axis[shuffled]), states)
    assert_close(w18_table.fires_alike(pair), torch.ones(40))
    late = pair.alike(torch.arange(40), late=True)
    assert late.gather(1, shuffled.argsort()[:, None]).min() > 0.999
    pair.fired[1] = pair.fired[1]._replace(word=(pair.fired[1].word + 777) % 2000)
    assert w18_table.fires_alike(pair).max() < 0.5


def test_both_exercises_read_what_the_dictionaries_do():
    """The saved table against the dictionaries themselves, on the first words of the pages."""
    try:
        states, runs = course_text.states(2), [load(width) for width in w18.RUNS.values()]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    arrays, _ = w18.table()
    kept = {name.removeprefix("rebuild, "): one for name, one in arrays.items()}
    codes = runs[0].encode(states)[:, kept["picks"]]
    for place, column in enumerate(kept["column"].tolist()):
        some = slice(int(kept["start, 0"][column]), int(kept["start, 0"][column + 1]))
        word, strength = kept["word, 0"][some], kept["strength, 0"][some]
        saved = torch.zeros(len(states)).index_put(
            (word[word < len(states)],), strength[word < len(states)]
        )
        assert_close(saved, codes[:, place], atol=0.02, rtol=1e-3)


def test_the_bars_add_up_to_the_two_averages():
    for run in core.saved("W18")["runs"].values():
        rows = run["by rarity"]
        for share in ("share of features", "share of firings"):
            assert sum(row[share] for row in rows) == pytest.approx(1, abs=0.004)
        for kind in ("features", "firings"):
            area = sum(row[f"share of {kind}"] * row[f"{kind} with a twin"] for row in rows)
            assert area == pytest.approx(run[f"share of {kind}"], abs=0.002)


# The guide


def guide() -> str:
    """The first exercise of W18, without the second one and the first-round study below it."""
    parts = re.split(r"(?m)^##+ ", README)
    return next(part for part in parts if part.startswith("W18"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W18")
    text, percent = guide(), w18.percent
    printed = w18.summary(result) + w18_layers.summary(core.saved("W18_layers"))
    ours, other = result["runs"].values()
    near = result["nearest neighbor in its own run"]
    shown = result["example"]
    cutoffs, activity = result["other cutoffs"], result["matched by activity"]
    first = shown["some of them"][0]
    common = {
        key: sum(row[key] for row in ours["by rarity"][-2:])
        for key in ("share of features", "share of firings")
    }

    def pair(row, words):
        return words.format(percent(row["share of features"]), percent(row["share of firings"]))

    def both(name, get):
        return f"| {name} | {percent(get(ours))} | {percent(get(other))} |"

    quotes = [
        f"median cosine of {near['median']:.2f}, and 99% are below {near['99%']:.2f}",
        f"By this rule {percent(ours['share of features'])} of our features have a twin",
        f"{result['words']:,} words",
        f"{other['features per word']:.0f} features per word, ours {ours['features per word']:.0f}",
        (
            f"by its strength, {percent(ours['share of strength'])} and "
            f"{percent(other['share of strength'])}"
        ),
        both("Features with a twin", lambda run: run["share of features"]),
        (
            f"| **Firings with a twin** | **{percent(ours['share of firings'])}** | "
            f"**{percent(other['share of firings'])}** |"
        ),
        both(
            "Twin rate among features that fire on 0 to 9 words",
            lambda run: run["by rarity"][0]["features with a twin"],
        ),
        both(
            "Twin rate among features that fire on 1,000 words or more",
            lambda run: run["by rarity"][-1]["features with a twin"],
        ),
        f"{shown['features that fire']} features of our 24,576-wide dictionary fire",
        f"{shown['of these with a twin']} of the {shown['features that fire']} features",
        f"its cosine is only {first['cosine']:.2f}",
        f"{first['match fires']:.1f} against {first['strength']:.1f}",
        f"Only {percent(common['share of features'])} of the features fire on 300 words or more",
        f"they make {percent(common['share of firings'])} of the firings",
        f"explains {percent(result['copies'])} of the other's",
        f"{percent(ours['match fires']['strongest'])} of the time",
        f"After the first 30 features it's {percent(ours['match fires']['after 30'])}",
        pair(cutoffs["0.7"], "{} of features and {} of firings have a twin"),
        pair(cutoffs["0.95"], "With 0.95 it's {} and {}"),
        f"fire often enough, and {activity['features']:,} do",
        pair(activity["twin by direction"], "{} of features and {} of firings have a twin by"),
        pair(activity["alike"]["0.8"], "but {} and {} have a partner that fires alike"),
        pair(activity["alike"]["0.5"], "With a looser cutoff of 0.5, it's {} and {}"),
    ]
    assert not [quote for quote in quotes if quote not in text]
    answers = text[text.index("```bash") : text.index("**Break it.**")]
    assert not [one for one in re.findall(r"\d+(?:\.\d+)?%", answers) if one not in printed]
    assert "‹ model›" in shown["text"]


def test_guide_quotes_the_other_layers():
    result = core.saved("W18_layers")
    layers, following = result["from layer 8 to layer"], result["to the next layer"]
    seven, six, three = (
        w18.percent(layers[layer]["0.9"]["share of features"]) for layer in ("7", "6", "3")
    )
    assert f"{seven} have a twin in its layer 7, {six} in layer 6, and {three} in layer 3" in README
    ours = result[w18_layers.OURS]["0.9"]["share of features"]
    everywhere = [*layers.values(), *following.values()]
    assert all(row["0.9"]["share of features"] < ours - 0.05 for row in everywhere)


@torch.no_grad()
def test_the_mistake_does_what_the_guide_says():
    """Random directions are too easy to beat: two halves of one dictionary look alike as well."""
    ours, theirs = (F.normalize(load(width).write, dim=1) for width in (24576, "other run"))
    ones, text = torch.ones(len(ours)), guide()
    _, twins, _ = broken()(ours, theirs, ones, 0.9)
    _, halves, _ = broken()(ours[::2], ours[1::2], ones[::2], 0.9)
    assert f"{w18.percent(twins)} of our features" in text[text.index("**Break it.**") :]
    assert f"{100 * halves:.1f}% of the features in one half" in text


def test_the_saved_result_can_be_drawn():
    assert w18.draw(core.saved("W18")).axes
