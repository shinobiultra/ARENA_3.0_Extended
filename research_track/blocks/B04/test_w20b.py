"""Compare W20's second exercise with planted features, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import course_text, w18_rare, w19b, w20, w20b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w20b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_own_and_borrowed"]


# The exercise


def right(*args):
    return w20b.own_and_borrowed(*args)


def with_loops(old, old_before, new, new_before, k=10):
    """One pair of features at a time, with plain Python sets."""
    features = range(old.shape[1])
    shown = [set(old_before[old[:, one].topk(k).indices].tolist()) for one in features]
    own, borrowed = [], []
    for feature in features:
        rates = []
        for words in shown:
            named = [place for place, one in enumerate(new_before.tolist()) if one in words]
            rates.append(sum(new[place, feature].item() > 0 for place in named) / len(named))
        own.append(rates.pop(feature))
        borrowed.append(sum(rates) / len(rates))
    return [own, borrowed, [(new[:, one] > 0).double().mean().item() for one in features]]


def with_the_first_exercise(old, old_before, new, new_before, k=10):
    """`both_ways` already gives the own rate. Roll the features to borrow every description."""
    count = old.shape[1]
    lent = torch.stack(
        [
            w20.both_ways(old.roll(shift, 1), old_before, new, new_before, k)[1]
            * (new > 0).sum(0)
            / named_places(old.roll(shift, 1), old_before, new_before, k)
            for shift in range(count)
        ]
    )
    return lent[0], lent[1:].mean(0), (new > 0).double().mean(0)


def named_places(old, old_before, new_before, k):
    shown = old_before[old.topk(k, dim=0).indices]
    return (new_before[:, None, None] == shown).any(1).sum(0)


@pytest.mark.parametrize("answer", [w20b.own_and_borrowed, with_loops, with_the_first_exercise])
def test_check_accepts_correct_answers(answer):
    w20b.check(answer)


def with_argsort(old, old_before, new, new_before, k):
    top = old.argsort(dim=0, descending=True)[:k]
    named = (new_before[:, None, None] == old_before[top]).any(1).float()
    rates = named.T @ (new > 0).float() / named.sum(0)[:, None]
    own = rates.diagonal()
    return own, (rates.sum(0) - own) / (len(rates) - 1), (new > 0).float().mean(0)


def test_every_sort_finds_the_same_strongest_places():
    """Among silent places the order is arbitrary, so each feature fires at least `k` times."""
    w20b.check(with_argsort)
    for seed, old, new, features, k in ((0, 40, 60, 5, 3), (1, 60, 40, 3, 2), (2, 100, 90, 6, 10)):
        assert (w20b.small_places(seed, old, new, features)[0] > 0).sum(0).min() >= k


def with_rate(place, new_rate):
    """The right answer, except for one of the three rates."""

    def answer(old, old_before, new, new_before, k):
        found = list(right(old, old_before, new, new_before, k))
        found[place] = new_rate(old, old_before, new, new_before, k)
        return found

    return answer


def rates(old, old_before, new, new_before, k):
    named = (new_before[:, None, None] == old_before[old.topk(k, dim=0).indices]).any(1).float()
    return named, named.T @ (new > 0).float() / named.sum(0)[:, None]


def share_of_the_firings(*args):
    named, _ = rates(*args)
    fires = args[2] > 0
    return (named * fires).sum(0) / fires.sum(0)


def changes_its_input(old, old_before, new, new_before, k):
    answer = right(old, old_before, new, new_before, k)
    new.clamp_(max=0.1)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Keep the feature"),
        (with_rate(1, lambda *args: rates(*args)[1].mean(0)), "include the feature's own"),
        (with_rate(1, lambda *args: right(*args)[2]), "second rate is off"),
        (lambda *args: (right(*args)[1], right(*args)[0], right(*args)[2]), "swapped"),
        (with_rate(0, share_of_the_firings), "divided by the number of firings"),
        (with_rate(0, lambda *args: right(*args)[2]), "names every place"),
        (with_rate(0, lambda o, ob, n, nb, k: right(o, ob, n, nb, 1)[0]), "you used 1"),
        (
            with_rate(0, lambda o, ob, n, nb, k: right(o, ob, n, nb, k + 1)[0]),
            "For k = 3 you used 4",
        ),
        (with_rate(0, lambda o, ob, n, nb, k: right(n, nb, n, nb, k)[0]), "on the old text"),
        (lambda o, ob, n, nb, k: right(o, ob, n * (n > 0.05), nb, k), "even a weak one"),
        (lambda o, ob, n, nb, k: right(o, ob, n * (n > 1e-4), nb, k), "even a weak one"),
        (lambda o, ob, n, nb, k: right(o, ob.byte(), n, nb.byte(), k), "rate is off"),
        (lambda *args: [100 * one for one in right(*args)], "percentages"),
        (lambda *args: [one.mean() for one in right(*args)], "one number per feature"),
        (lambda *args: right(*args)[:2], "three rates"),
        (changes_its_input, "changed one of its inputs"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w20b.check(mistake)


# The experiment


@pytest.fixture
def planted(monkeypatch):
    """Three features fire on word 7. Two of them only fire after one other word (3 or 4), so their
    descriptions differ. The third fires on every third 7, whatever comes before."""
    monkeypatch.setattr(core, "load", lambda: (None, None))
    words = torch.tensor([3, 7, 4, 7, 5, 7, 6, 7]).repeat(300)
    before = w20.words_before(words)
    sevens = (words == 7).nonzero()[:, 0]
    after = {one: sevens[before[sevens] == one] for one in (3, 4)}
    parts = [(after[3], 0), (after[4], 1), (sevens[::3], 2)]
    fired = course_text.Firings(
        torch.cat([place for place, _ in parts]),
        torch.cat([torch.full_like(place, feature) for place, feature in parts]),
        torch.cat([1 + place / 1e4 for place, _ in parts]),
    )
    monkeypatch.setattr(w20b, "WIDTH", 3)
    found = w20.describe(w20.both_ways, words, fired, 3)
    assert found.feature.tolist() == [0, 1, 2]
    return w20b.groups(words, fired, found)


@pytest.mark.parametrize("answer", [w20b.own_and_borrowed, with_loops, with_the_first_exercise])
def test_the_swap_tells_planted_features_apart(planted, answer):
    """Each of features 0 and 1 follows its own description and never the other's. For feature 2, all
    descriptions are equally good, because it doesn't care what comes before."""
    table = w20b.swap_descriptions(answer, planted)
    own, borrowed, anywhere = (table[name] for name in w20b.RATES)
    assert_close(own, torch.tensor([1, 1, 1 / 3], dtype=own.dtype), atol=0.01, rtol=0)
    assert_close(borrowed, torch.tensor([1 / 8, 1 / 8, 1 / 3], dtype=own.dtype), atol=0.01, rtol=0)
    assert_close(anywhere, torch.tensor([1 / 4, 1 / 4, 1 / 3], dtype=own.dtype), atol=0.01, rtol=0)
    result = w20b.reported(table)
    assert result["features"] == 3 and result["words"] == 1
    assert result["own minus borrowed"]["words where it is higher"] == 1
    assert result["gains at most one point"] == {"features": 1, "fires nearly always anyway": 0}
    assert result["gains 20 points or more"] == 2


def test_a_description_that_says_nothing_gains_nothing(planted):
    generator = torch.Generator().manual_seed(0)
    (one,) = planted
    old, new = (torch.randint(3, (len(part),), generator=generator) for part in (one.old, one.new))
    noise = [one._replace(old_before=old, new_before=new)]
    table = w20b.swap_descriptions(w20b.own_and_borrowed, noise)
    own, borrowed, anywhere = (table[name] for name in w20b.RATES)
    assert_close(own, anywhere, atol=0.08, rtol=0)
    assert_close(own, borrowed, atol=0.08, rtol=0)


def test_the_best_loan_can_be_as_good_as_the_own_description(planted):
    """Features 0 and 1 have the only list that names their places. Feature 2 fires at a third of the
    places whatever a list says, so there chance decides."""
    found = w20b.against_every_list(planted)
    assert found["own is best"] in (2, 3) and found["own is best"] + found["tied"] <= 3
    assert 2 / 3 <= found["own is best by chance"] <= 1 + 1e-6
    (one,) = planted
    twins = [one._replace(old=one.old[:, [0, 0]], new=one.new[:, [0, 0]])]
    assert w20b.against_every_list(twins) == {
        "own is best": 0,
        "tied": 2,
        "tied with a list that names the same places": 2,
        "own is best by chance": 0,
    }


def test_twins_with_one_list_cannot_gain(planted):
    """Features 0 and 1 name other places. Give both the same old text, and no list is better."""
    (one,) = planted
    assert not w20b.same_places(planted)[:, 1].any()
    twins = one._replace(
        features=one.features[:2],
        old=one.old[:, [0, 0]],
        new=one.new[:, :2],
        firings=one.firings[:2],
    )
    assert w20b.same_places([twins]).all()
    chosen = [one, twins]
    table = w20b.swap_descriptions(w20b.own_and_borrowed, chosen)
    found = w20b.without_a_choice(table, w20b.same_places(chosen)[:, 1])
    assert found["every list names the same places"] == 2
    assert found["features whose lists differ"] == 3
    lead = table[w20b.RATES[0]] - table[w20b.RATES[1]]
    assert lead[3:].abs().max() == 0 and found["their mean gain"] == pytest.approx(lead[:3].mean())
    assert found["interval"] == pytest.approx([lead[:3].mean().item()] * 2)


def test_no_comparison_when_all_lists_name_the_same_places(planted):
    (one,) = planted
    identical = [
        one._replace(
            old_before=torch.zeros_like(one.old_before),
            new_before=torch.zeros_like(one.new_before),
        )
    ]
    table = w20b.swap_descriptions(w20b.own_and_borrowed, identical)
    stuck = w20b.same_places(identical)[:, 1]
    assert stuck.all()
    found = w20b.without_a_choice(table, stuck)
    assert found["features whose lists differ"] == 0
    assert found["their mean gain"] is None and found["interval"] is None
    result = {
        "word before": w20b.reported(table),
        "words in each half": len(one.new),
        "against every other description": w20b.against_every_list(identical),
        "lists that name the same places": found,
        "firings that the own description names": w20.median(w20b.missed(identical)),
        "by word": [],
        "example": [],
    }
    assert "mean gain and interval unavailable" in w20b.summary(core.readable(result))


def test_a_loss_is_in_the_one_point_group_even_when_the_lists_differ():
    own, borrowed, anywhere = w20b.RATES
    table = {
        "word": torch.tensor([7, 7]),
        own: torch.tensor([0.25, 0.75], dtype=torch.double),
        borrowed: torch.tensor([0.5, 0.25], dtype=torch.double),
        anywhere: torch.tensor([0.4, 0.5], dtype=torch.double),
    }
    found = w20b.without_a_choice(table, torch.tensor([False, False]))
    assert found["gain nothing, though the lists differ"]["the others"] == 1
    assert found["their mean gain"] == 0.125


def test_the_own_description_misses_what_it_does_not_name(planted):
    """Feature 0 fires only at the places that its description names, so nothing is missed."""
    assert_close(w20b.missed(planted)[:2], torch.ones(2))


@torch.no_grad()
def test_the_experiment_takes_any_answer_that_the_check_accepts():
    try:
        ours, loops = (
            w20b.experiment(own_and_borrowed=one, count=48)
            for one in (w20b.own_and_borrowed, with_loops)
        )
    except OSError:
        pytest.skip("GPT-2 or the dictionaries are not in the local cache")
    assert core.readable(ours) == core.readable(loops)
    assert ours["word before"]["features"] > 20


# The guide


def guide() -> str:
    """The second exercise of W20, on one line."""
    week = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W20"))
    second = week.split("### Second exercise")[1]
    return " ".join(re.split(r"(?m)^### ", second)[0].split())


def test_guide_quotes_the_saved_result():
    result, text, percent = core.saved("W20b"), guide(), w20.percent
    main, every = result["word before"], result["against every other description"]
    own, borrowed, anywhere = (main["rates"][name] for name in w20b.RATES)
    gap, group = main["own minus borrowed"], main["gains at most one point"]
    the = next(row for row in result["by word"] if row["word"] == " the")
    stuck = result["lists that name the same places"]
    different = stuck["gain nothing, though the lists differ"]
    one, two = result["example"]

    def short(row):
        return w20b.show(row).replace("%]", "]").replace("%,", ",")

    points, interval = w20b.lead(main).lstrip("+").split(" ", 1)
    apart = 100 * (own["median"] - borrowed["median"])
    # Two coordinates rounded to thousandths can shift a difference by a thousandth.
    own_dots, borrowed_dots = (result["dots"][name] for name in w20b.RATES[:2])
    losses = [
        round(1000 * b) - round(1000 * a) for a, b in zip(own_dots, borrowed_dots, strict=True)
    ]
    named = one["places its own description names"]
    quotes = [
        f"leaves {main['features']} features and {main['words']} words",
        f"it's {the['features']} of the 54",
        f"the median feature fires {percent(anywhere['median'])} of the time",
        f"| {main['features']} features, medians |",
        f"| **{short(own)}** |",
        f"| {short(borrowed)} |",
        f"| {short(anywhere)} |",
        f"The first two medians are {apart:.1f} points apart",
        f"{points} points on average {interval}, with a median of {100 * gap['median']:.1f}.",
        f"Of the {main['features']} features, {group['features']} gain at most one point",
        (
            f"at least {sum(x > 11 for x in losses)} lose more than one point, "
            f"including {sum(x > 51 for x in losses)} that lose more than five"
        ),
        (
            f"For {stuck['every list names the same places']} of the {group['features']}, "
            "a tie is guaranteed"
        ),
        (
            f"Across all {stuck['features whose lists differ']} features whose lists name "
            f"different places, the mean gain is {100 * stuck['their mean gain']:.1f} points"
        ),
        (
            f"Another {different['fires nearly always']} fire on {percent(w20b.ALWAYS)} or more "
            "of their word's places anyway"
        ),
        f"explain the remaining {different['the others']}?",
        f"For {every['own is best']} of the {main['features']} features, the own description",
        f"it would be about {every['own is best by chance']:.0f}.",
        f"For {main['features'] - every['own is best'] - every['tied']}, another list is better",
        (
            f"and {every['tied']} are ties "
            f"({every['tied with a list that names the same places']} with a list that names the same"
        ),
        f"has only {percent(result['firings that the own description names'])} at the places",
        f"feature (orange) fires on just {percent(the[w20b.RATES[0]])}",
        f"Feature {one['feature']} fires on {one['fires']} of the {the['places']} new *the*",
        f"Of the {named} after *in*, it fires on {one['fires there']}",
        (
            f"Feature {two['feature']} fires on {two['fires there']} of the "
            f"{two['places its own description names']} places that its own list names, but on "
            f"only {two['fires at those']} of the {named}"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    parts = stuck["every list names the same places"], *different.values()
    assert sum(parts) == group["features"]
    always = stuck["of these, fires nearly always"] + different["fires nearly always"]
    assert always == group["fires nearly always anyway"]
    assert parts[0] + stuck["features whose lists differ"] == main["features"]
    assert w20b.lead(main) in w20b.summary(result)


def test_guide_shows_the_saved_examples():
    for row in core.saved("W20b")["example"]:
        for example in row["examples"]:
            assert " ".join(example.split()) in guide()
    assert core.saved("W20b")["example"][0]["words before"] == {" in": 10}
    assert core.saved("W20b")["example"][1]["words before"][" in"] == 1


def test_guide_quotes_the_other_layers():
    result, text = core.saved("W20_models"), guide()
    layers, web = result["layers"], result["web text"]["word before"]
    points, interval = w20b.lead(web).lstrip("+").split(" ", 1)
    leads = [
        100 * layers[name]["word before"]["own minus borrowed"]["mean"]
        for name in layers
        if int(name) >= 3
    ]
    quotes = [
        f"leads by {min(leads):.1f} to {max(leads):.1f} points after 3 blocks",
        f"with ours on web text by {points} {interval}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert abs(layers["0"]["word before"]["own minus borrowed"]["mean"]) < 0.005


def test_every_saved_result_can_be_drawn():
    result = core.saved("W20b")
    assert w20b.draw(result).axes
    turned = result["dots"]
    turned[w20b.RATES[0]], turned[w20b.RATES[1]] = turned[w20b.RATES[1]], turned[w20b.RATES[0]]
    assert w20b.draw(result).axes


def test_the_split_counts_each_feature_once():
    best = torch.tensor([0.6, 0.4, 0.8, 0.1, 0.9, 0.6])
    twin = torch.tensor([True, False, True, False, True, False])
    rows = w18_rare.split(best, twin, count=torch.tensor([10, 29, 30, 299, 300, 9000]))
    assert [row["features"] for row in rows.values()] == [2, 1, 1, 2]
    rare, common = rows[w18_rare.RAREST], rows[w18_rare.MOST_COMMON]
    assert rare["has a twin"]["share"] == common["has a twin"]["share"] == 0.5
    assert (rare["missing at 0.5"]["count"], common["missing at 0.5"]["count"]) == (1, 0)
    assert (rare["missing at 0.7"]["count"], common["missing at 0.7"]["count"]) == (2, 1)


def test_the_closing_table_quotes_the_rarest_features():
    bands = core.saved("W18_rare")["by how many words a feature fires on"]
    rare, common = bands[w18_rare.RAREST], bands[w18_rare.MOST_COMMON]
    text = README.split("### Looking back")[1].split("### Bonus")[0]
    (half, half_common), (more, more_common) = (
        [w20.percent(row[f"missing at {bar}"]["count"] / row["features"]) for row in (rare, common)]
        for bar in w18_rare.BARS
    )
    fewer, more_words = w18_rare.BANDS[w18_rare.RAREST][1], w18_rare.BANDS[w18_rare.MOST_COMMON][0]
    assert (
        f"it fails for {half} of the features on fewer than {fewer} words, and for {half_common} of "
        f"those on {more_words} or more"
    ) in text
    assert f"at a bar of 0.7 it's {more} and {more_common} (`w18_rare`)" in text
    # The intervals of the two groups touch, but each average lies outside the other one.
    low, high = rare["missing at 0.5"]["interval"]
    assert not low <= common["missing at 0.5"]["share"] <= high


def test_the_closing_table_quotes_all_five_weeks():
    week = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W20"))
    text = week.split("### Looking back")[1].split("### Bonus")[0]
    damage = {
        name: row["divergence"]["mean"] for name, row in core.saved("W16")["stand-ins"].items()
    }
    copy, push = damage["dictionary's copy"], damage["random, same distance and length"]
    full = core.saved("W16")["copy over"]["random, stretched to full length"]
    jobs = {name: row["job"] for name, row in core.saved("W17")["copies"].items()}
    right = {name: job["right"] / job["of"] for name, job in jobs.items()}
    ours = core.saved("W18")["runs"]["our run"]
    looser, partners = core.saved("W18")["matched by activity"]["alike"].values()
    chosen, words = core.saved("W19b"), core.saved("W20")
    alike, _, _, other, _, _ = (
        w20.percent(row["mean"]) for row in chosen["features"]["scores"].values()
    )
    best = w20.percent(chosen["best on two topics, tested on the third"]["mean"])
    small = core.saved("W19_models")["GPT-2's state"]["768 features"]
    narrow, added = small["scores"][w19b.ALIKE], small["gains"][w19b.WORDS]
    quotes = [
        f"The copy does {copy / push:.1f} times the damage",
        f"{full['mean']:.1f} times if both are stretched to full length",
        f"{w20.percent(ours['share of features'])} of the features have a twin",
        f"only {w20.percent(ours['share of firings'])} of the firings",
        f"{alike} with 20 labels that are all alike, {other} if ten of them use other words",
        f"Choosing with 240 labels across two topics gives {best} on the third",
        f"other words still add {w19b.gain(added).lstrip('+').replace(' ', ' points ', 1)}",
        f"one of only 768 features gets {w20.percent(narrow['mean'])}",
        f"20 features together get {w20.percent(chosen['20 features together']['mean'])}",
        f"the median feature fire {w20.percent(words['word makes it fire']['median'])} of the time",
        f"the median is {w20.percent(words['every word counted once']['word makes it fire'])}",
        f"{w20.percent(right['6144'])} against {w20.percent(right["only coordinate 447 moved"])} right words",
        "it's {} and {}".format(
            *(w20.percent(partners[name]) for name in ("share of features", "share of firings"))
        ),
        "and with a looser cutoff {} and {}".format(
            *(w20.percent(looser[name]) for name in ("share of features", "share of firings"))
        ),
        f"just as short gets {w20.percent(right["random, same length as copy"])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "Against pushes that look like real changes, the copy does less damage"
    second = core.saved("W16b")
    assert second["copy"]["damage"]["mean"] < second["pushes"]["natural noise"]["damage"]["mean"]
