"""Check W28's second exercise against wrong answers, known luck and its saved results."""

import re
from functools import partial
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import decoders, w28, w28_models, w28b
from . import gpt2_core as core

LENSES = w28b.LOGIT, w28_models.J_LENS
README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w28b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_luck"]


# The exercise


def exchanges_the_states(ranks, rule, draws):
    own = torch.arange(ranks.shape[1])
    score = rule(torch.stack([one.diagonal() for one in ranks]))
    lucky = [rule(ranks[:, torch.randperm(len(own)), own]) for _ in range(draws)]
    return score, torch.tensor(lucky), sum(one >= score for one in lucky) / draws


def with_loops_and_a_list(ranks, rule, draws):
    layers, count, _ = ranks.shape

    def ask(order):
        rows = [[int(ranks[l, i, order[i]]) for i in range(count)] for l in range(layers)]
        return rule(torch.tensor(rows))

    score = ask(range(count))
    lucky = [ask(torch.randperm(count).tolist()) for _ in range(draws)]
    return [score, lucky, sum(one >= score for one in lucky) / draws]


@pytest.mark.parametrize("answer", [w28b.luck, exchanges_the_states, with_loops_and_a_list])
def test_check_accepts_correct_answers(answer):
    w28b.check(answer)


def variant(order=None, share=None):
    """The right function with another way to exchange, or another share."""

    def answer(ranks, rule, draws):
        own = torch.arange(ranks.shape[1])
        score = rule(ranks[:, own, own])
        order_of = order or (lambda count: torch.randperm(count))
        lucky = torch.tensor([rule(ranks[:, own, order_of(len(own))]) for _ in range(draws)])
        return score, lucky, (share or (lambda a, b: (a >= b).float().mean().item()))(lucky, score)

    return answer


@pytest.mark.parametrize("seed", [22, 117])
def test_check_allows_chance_identities_and_missing_fixed_points(seed):
    """A lawful sample can include an identity, or miss a particular fixed point entirely."""
    generator = torch.Generator().manual_seed(seed)
    seen = []

    def exchange(count):
        order = torch.randperm(count, generator=generator)
        seen.append(order)
        return order

    before = torch.get_rng_state()
    w28b.check(variant(order=exchange))
    assert torch.equal(torch.get_rng_state(), before)
    assert len(seen) == 40
    kept = torch.stack(seen) == torch.arange(7)
    if seed == 22:
        assert kept[22].all()  # draw 23
    else:
        assert not kept[:, 0].any()


def derangement(count):
    own = torch.arange(count)
    while True:
        order = torch.randperm(count)
        if (order != own).all():
            return order


def shuffle_columns(ranks, rule, draws, fix_first=False):
    """Reorder columns after assigning capitals. A fixed state can hide in any column."""
    own = torch.arange(ranks.shape[1])
    score = rule(ranks[:, own, own])
    lucky = []
    for _ in range(draws):
        order = own.clone()
        start = int(fix_first)
        order[start:] = start + torch.randperm(len(own) - start)
        columns = torch.randperm(len(own))
        lucky.append(rule(ranks[:, columns, order[columns]]))
    return score, torch.tensor(lucky), sum(one >= score for one in lucky) / draws


def test_check_allows_shuffling_both_axes():
    w28b.check(shuffle_columns)


def plus_one(lucky, score):
    return (1 + int((lucky >= score).sum())) / (1 + len(lucky))


def invented(ranks, rule, draws, value):
    """The right exchanges, but every lucky score is made up."""
    score, _, _ = w28b.luck(ranks, rule, draws)
    return score, torch.full((draws,), value), float(value >= score)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "for all layers together"),
        (variant(order=lambda count: torch.randint(count, (count,))), "asked for twice"),
        (variant(order=lambda count: torch.arange(count)), "in every draw"),
        (variant(order=lambda count: torch.arange(count).roll(1)), "new random exchange"),
        (partial(shuffle_columns, fix_first=True), "same capital in every draw"),
        (variant(order=derangement), "kept its own capital"),
        (variant(share=plus_one), "divide by `draws`"),
        (variant(share=lambda a, b: (a > b).float().mean().item()), "as high as the reader's, too"),
        (variant(share=lambda a, b: (a == b).float().mean().item()), "at least as high"),
        (variant(share=lambda a, b: a.mean().item()), "at least as high"),
        (lambda r, rule, n: rule(r[:, range(7), range(7)]), "three things"),
        (lambda r, rule, n: (0.0, *w28b.luck(r, rule, n)[1:]), "first thing to return"),
        (lambda r, rule, n: w28b.luck(r, rule, n - 1), "one for each draw"),
        (lambda r, rule, n: w28b.luck(r.flip(0), rule, n), "layers in their order"),
        (lambda r, rule, n: invented(r, rule, n, 0.0), "what `rule` returned"),
        (lambda r, rule, n: invented(r, rule, n, 1.0), "what `rule` returned"),
        (lambda r, rule, n: w28b.luck(r, lambda p: rule(p.T), n), "shape"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w28b.check(mistake)


# The luck of readers that we understand


def ranks_of(scores):
    return (scores[..., None, :] > scores[..., :, None]).sum(-1)


def test_luck_counts_ties_and_distinguishes_nearby_scores():
    ranks = torch.zeros(1, 2, 2)
    scores = iter([0.5, 0.5 - 1e-10, 0.5, 0.5 + 1e-10])
    score, lucky, share = w28b.luck(ranks, lambda _: next(scores), 3)
    assert score == 0.5 and lucky.tolist() == [0.5 - 1e-10, 0.5, 0.5 + 1e-10]
    assert share == 2 / 3
    assert w28b.luck(ranks, lambda _: 0.5, 3)[-1] == 1


def test_tying_the_95th_percentile_does_not_beat_it():
    ranks = torch.zeros(1, 7, 7)
    assert not w28b.beats_its_luck(ranks, k=1)


def test_one_case_rejects_smoothed_shares():
    ranks = 1 - torch.eye(7)[None]
    with pytest.raises(AssertionError, match="divide by the number of draws"):
        w28b.one_case(variant(share=plus_one), w28.recall, ranks, k=1, draws=1000)


def test_summary_distinguishes_percentiles_from_tail_counts():
    saved = core.saved("W28b")
    text = w28b.summary(saved)
    assert "95% below" not in text and "95th percentile" in text
    assert "including ties" in text
    gpt, smol = text.split("SmolLM2")
    assert re.search(r"random matrix, nine depths, top 10\s+93%\s+88%\s+93%\s+143\b", gpt)
    assert re.search(r"logit lens, first 5 depths, top 10\s+82%\s+61%\s+72%\s+3\b", smol)


def test_summary_keeps_counts_after_notebook_rounding():
    def three_ties(ranks, rule, draws):
        lucky = torch.zeros(draws)
        lucky[:3] = 1
        return 1, lucky, 3 / draws

    draws = 10_000
    case = w28b.one_case(three_ties, w28.recall, torch.zeros(1, 7, 7), k=1, draws=draws)
    row = {"countries": 7, "of": 7, "blocks run": [1], "cases": {"toy": case}, w28b.ABOVE: {}}
    result = core.readable({"exchanges": draws, "models": {"test": row}})
    assert re.search(r"toy\s+100%\s+0%\s+0%\s+3\b", w28b.summary(result))


@pytest.mark.parametrize("alike", [False, True])
def test_luck_counts_the_tries(alike):
    """Nine independent layers are nine tries. Nine copies of one layer are one."""
    layers, count, k = 9, 46, 10
    generator = torch.Generator().manual_seed(0)
    scores = torch.randn(1 if alike else layers, count, count, generator=generator)
    ranks = ranks_of(scores.expand(layers, -1, -1))
    torch.manual_seed(0)
    _, lucky, _ = w28b.luck(ranks, partial(w28.recall, k=k), 300)
    wanted = w28b.independent_tries(1 if alike else layers, k, count)
    assert 100 * lucky.mean().item() == pytest.approx(wanted, abs=3)
    tries = w28b.like_tries(100 * lucky.mean().item(), k, count)
    assert tries == pytest.approx(1 if alike else layers, rel=0.2)


def test_only_a_reader_of_the_country_loses_within_a_region():
    """A reader that knows the region gets its luck back there. One that knows the country doesn't."""
    names = list(w28b.push.CAPITALS)
    assert sorted(names) == sorted(" ".join(w28b.REGIONS.values()).split())
    region = {name: here for here, text in w28b.REGIONS.items() for name in text.split()}
    near = torch.tensor([[region[a] == region[b] for b in names] for a in names])
    own = torch.eye(len(names), dtype=torch.bool)
    for knows, everywhere, nearby in ((near, near, 1.0), (own, own, len(w28b.REGIONS) / 46)):
        ranks = (~knows).long().expand(3, -1, -1)
        found = w28b.within_regions(ranks, 1, names, 400)
        torch.manual_seed(0)
        _, lucky, _ = w28b.luck(ranks, partial(w28.recall, k=1), 400)
        assert found["score"] == pytest.approx(100)
        assert found["luck, average"] == pytest.approx(100 * nearby, abs=2)
        assert found["share of lucky scores as high"] == float(nearby == 1)
        assert lucky.mean().item() == pytest.approx(everywhere.float().mean().item(), abs=0.02)


def test_regional_exchanges_keep_the_same_assignment_across_depths():
    # France and Italy trade ranks at the second depth. Canada always keeps its capital.
    ranks = torch.tensor([[[0, 1, 2], [1, 0, 2], [1, 2, 0]], [[1, 0, 2], [0, 1, 2], [1, 2, 0]]])
    state = torch.random.get_rng_state()
    case = w28b.within_regions(ranks, 1, ["France", "Italy", "Canada"], 1001)
    assert case["score"] == case["luck, average"] == case["luck, 95th percentile"] == 100
    assert case["lucky scores as high"] == 1001
    assert torch.equal(state, torch.random.get_rng_state())


def test_regional_draws_are_joint_even_if_the_learner_returns_sorted_scores(monkeypatch):
    # Four pairs, each independently correct with probability 1/2. All eight capitals
    # are correct with probability 1/16. Matching each region's best draw gives ~1/2.
    names = [name for region in w28b.REGIONS.values() for name in region.split()[:2]]
    ids = torch.arange(len(names))
    ranks = (ids[:, None] - ids).remainder(len(ids))[None]

    def ordered(ranks, rule, draws):
        score, scores, tail = w28b.luck(ranks, rule, draws)
        return score, scores.sort().values, tail

    class Model:
        @staticmethod
        def at_depth(share):
            return round(12 * share)

    class Countries:
        pairs = dict.fromkeys(names)
        capitals = ids

        def __init__(self, model):
            pass

        def states(self, sentence):
            return torch.zeros(13, len(names), 1)

    monkeypatch.setattr(w28b.decoders, "load", lambda name: Model())
    monkeypatch.setattr(w28b, "Countries", Countries)
    monkeypatch.setattr(w28b, "all_places", lambda *args: ranks.expand(9, -1, -1))
    monkeypatch.setattr(w28b, "K", 2)
    w28b.check(ordered)

    def regional(fn):
        result = w28b.experiment(luck=fn, models=["toy"], other_halves=False)
        return result["models"]["toy"][w28b.NEARBY]

    found = regional(ordered)
    assert found == regional(w28b.luck)
    first = found["logit lens, nine depths, top 1"]
    assert first["score"] == 100
    assert first["share of lucky scores as high"] == pytest.approx(1 / 16, abs=0.025)


def test_the_wrong_version_turns_copies_into_new_tries():
    scores = torch.randn(1, 46, 46, generator=torch.Generator().manual_seed(0))
    ranks = ranks_of(scores.expand(9, -1, -1))
    torch.manual_seed(0)
    _, lucky, _ = broken()(ranks, partial(w28.recall, k=10), 300)
    assert 100 * lucky.mean().item() == pytest.approx(w28b.independent_tries(9, 10, 46), abs=3)


# The experiment


@torch.no_grad()
def test_places_are_those_of_the_first_exercise():
    try:
        model = decoders.load("GPT-2")
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    countries = w28b.Countries(model)
    states = countries.states(w28.SENTENCE)[list(w28.LAYERS)]
    first, second = w28b.halves(len(countries.capitals))
    assert torch.equal(first, w28.halves()[0]) and torch.equal(second, w28.halves()[1])
    ranks = w28b.all_places(model, states, countries.capitals)
    assert torch.equal(ranks.sort(-1).values, torch.arange(46).expand_as(ranks))
    relative = states[2, second] - states[2, first].mean(0)
    scores = core.lens(relative)[:, countries.capitals]
    own = scores.gather(1, second[:, None])
    assert torch.equal(ranks[2, second, second], (scores > own).sum(1))


def test_gpt2_gives_the_scores_of_the_first_exercise():
    first = core.saved("W28")
    cases = core.saved("W28b")["models"]["GPT-2"]["cases"]
    loose = first["scores"]["top 10"][f"only the capitals, {w28.BEST}"]
    assert cases["logit lens, nine depths, top 10"]["score"] == loose["logit lens"]["percent"]
    low, high = loose["random matrix"]["lowest and highest draw"]
    assert low <= cases["random matrix, nine depths, top 10"]["score"] <= high


# The guide


def guide(second: bool) -> str:
    """The first or the second exercise of W28, without the bonus."""
    week = re.split(r"(?m)^## ", README)
    week = next(part for part in week if part.startswith("W28")).split("### Bonus")[0]
    return week.split("### Second exercise")[second]


def test_guide_quotes_the_saved_result():
    result, wide = core.saved("W28b"), core.saved("W28_models")
    text, percent = guide(second=True), w28b.percent
    gpt, smol = (row["cases"] for row in result["models"].values())
    ten, one = (smol[w28b.logit_case(w28b.HALF, k)] for k in (10, 1))
    nine = gpt["logit lens, nine depths, top 10"]
    noise = gpt["random matrix, nine depths, top 10"]
    as_high = round(result["exchanges"] * ten["share of lucky scores as high"])
    by_split = result["models"]["SmolLM2"][w28b.ABOVE]
    luck = [percent(wide["SmolLM2"]["nine depths"][lens]["luck, average"]) for lens in LENSES]
    near_gpt, near_smol = (row[w28b.NEARBY] for row in result["models"].values())
    near_ten, near_first = (near_gpt[f"logit lens, nine depths, top {k}"] for k in (10, 1))
    assert near_ten["score"] == nine["score"] == 100
    assert near_ten["share of lucky scores as high"] == 0
    five = near_smol[w28b.logit_case(w28b.HALF, 10)]
    all_depths = near_smol["logit lens, nine depths, top 10"]
    countries = result["models"]["GPT-2"]["countries"]
    quotes = [
        f"in the top ten for {percent(ten['score'])} of the countries",
        f"it comes first for {percent(one['score'])}",
        f"get {' and '.join(percent(row['independent tries would give']) for row in (ten, one))}",
        f"like nine ({percent(nine['independent tries would give'])})",
        f"like one try ({percent(w28b.independent_tries(1, w28b.K, 46))})",
        "like two or three ({} to {})".format(
            *(percent(w28b.independent_tries(tries, w28b.K, 46)) for tries in (2, 3))
        ),
        f"each of {result['models']['SmolLM2']['countries']} countries",
        f"logit lens scores {percent(nine['luck, average'])} by luck",
        f"like {nine['like this many independent tries']:.1f} independent tries",
        (
            f"The random matrix scores {percent(noise['luck, average'])} by luck, close to the "
            f"{percent(noise['independent tries would give'])} of nine independent tries"
        ),
        f"in its top ten for {percent(ten['luck, average'])}",
        f"only {as_high} of {result['exchanges']:,} exchanges reach {percent(ten['score'])}",
        f"{percent(100 * one['share of lucky scores as high'])} of the exchanges do as well",
        (
            "In {} of 100 splits the top-ten score is above the 95th percentile of its lucky "
            "scores, the score for first place in only {}".format(
                *(by_split[w28b.logit_case(w28b.HALF, k)] for k in (10, 1))
            )
        ),
        "logit lens gets {} by luck and its J-lens {}".format(*luck),
        (
            f"SmolLM2 gets {percent(five['luck, average'])} at five depths "
            f"and {percent(all_depths['luck, average'])} at nine"
        ),
        f"rises from {percent(nine['luck, average'])} to {percent(near_ten['luck, average'])}",
        f"GPT-2 gets {countries} of {countries} with the right capitals",
        f"none of our {result['exchanges']:,} regional exchanges matches it",
        f"GPT-2 gets {percent(near_first['score'])}, against {percent(near_first['luck, average'])}",
    ]
    assert len(w28b.REGIONS) == 4 and near_ten["luck, average"] == pytest.approx(80, abs=2)
    assert not [quote for quote in quotes if quote not in text]
    for reader in (ten, one):  # both scores exceed the average for five independent tries
        assert reader["score"] > reader["independent tries would give"]


def test_two_depths_beat_their_luck_more_clearly():
    """The notebook's last question for this exercise, and its answer."""
    pytest.importorskip("nbformat")
    from .build_notebooks import PLAY

    _, call, *answer = PLAY["W28b"]
    assert "first=2" in call
    try:
        result = w28b.experiment(models=["SmolLM2"], first=2, other_halves=False)
    except OSError:
        pytest.skip("SmolLM2 is not in the local cache")
    two = result["models"]["SmolLM2"]["cases"][w28b.logit_case(2, 10)]
    five = core.saved("W28b")["models"]["SmolLM2"]["cases"][w28b.logit_case(w28b.HALF, 10)]
    assert two["share of lucky scores as high"] == 0 < five["share of lucky scores as high"]
    assert two["score"] < five["score"] and two["luck, average"] < five["luck, average"]
    quote = f"{w28b.percent(two['score'])} against {w28b.percent(two['luck, average'])}"
    assert all(quote in text for text in answer)


def test_the_mistake_does_what_the_guide_says():
    try:
        result = w28b.experiment(luck=broken(), models=["SmolLM2"], other_halves=False)
    except OSError:
        pytest.skip("SmolLM2 is not in the local cache")
    case = w28b.logit_case(w28b.HALF, 10)
    now = result["models"]["SmolLM2"]["cases"][case]
    right = core.saved("W28b")["models"]["SmolLM2"]["cases"][case]
    before, after = (w28b.percent(row["luck, average"]) for row in (right, now))
    as_high = w28b.percent(100 * now["share of lucky scores as high"])
    text = guide(second=True)
    assert f"luck rises from {before} to {after}, and {as_high} of the exchanges" in text
    assert now["share of lucky scores as high"] > 0.05 > right["share of lucky scores as high"]


def test_a_rerun_gives_the_saved_result():
    try:
        again = core.readable(w28b.experiment(models=["GPT-2"]))
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    assert again["models"]["GPT-2"] == core.saved("W28b")["models"]["GPT-2"]


def test_long_run_names_the_tested_layers_and_handles_ties():
    wide = core.saved("W28_models")
    text = w28_models.summary(wide)
    assert "95th percentile" in text and "95% below" not in text
    assert "every layer" not in text
    for row in wide.values():
        assert f"blocks {row['depths'][0]}–{row['depths'][-1]}" in text


def test_the_long_run_agrees_with_the_notebook():
    result, wide = core.saved("W28b"), core.saved("W28_models")
    for name, row in result["models"].items():
        found = wide[name]["nine depths"][w28b.LOGIT]
        assert wide[name]["depths"] == row["blocks run"]
        assert found["score"] == row["cases"]["logit lens, nine depths, top 10"]["score"]
    first = core.saved("W28")["scores"]["top 10"][w28.STRICT]
    chosen = wide["GPT-2"]["each lens at its chosen depth"]["all nine depths"]["percent"]
    assert chosen == {reader: first[reader]["percent"] for reader in chosen}


def test_the_figures_draw():
    assert w28b.draw(core.saved("W28b")).axes
    assert w28_models.draw(core.saved("W28_models")).axes
