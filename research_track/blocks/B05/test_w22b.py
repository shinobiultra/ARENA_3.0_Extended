"""Check W22's second exercise against wrong answers, the scores behind it and its saved results."""

import random
import re
from textwrap import dedent

import pytest

pytest.importorskip("nbformat")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import build_notebooks, w22_models, w22b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core


@pytest.fixture(scope="module")
def model():
    try:
        return gpt2.load()
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {}
    exec(dedent(w22b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_compare_second_wording"]


# The exercise


def with_loops(orders, prune, paper, second, sample):
    """Yes or no as a score, lists instead of tuples, and random heads one at a time."""

    def passes_both(kept):
        return float(paper(kept) >= 0.8 and second(kept) >= 0.8)

    found = {name: [] for name in w22b.RECIPES}
    for order in orders:
        one, both = list(prune(order, paper, 0.8)), list(prune(order, passes_both, 1))
        larger = list(one)
        while len(larger) < len(both):
            larger += sample([head for head in order if head not in larger], 1)
        cost = {gone: paper([*order]) - paper([h for h in order if h != gone]) for gone in order}
        found["one wording"].append(one)
        found["both wordings"].append(both)
        found["random heads"].append(larger)
        found["single removal"].append(
            sorted(order, key=cost.__getitem__, reverse=True)[: len(both)]
        )
    return found


def with_a_shuffle(orders, prune, paper, second, sample):
    """Shuffle all other heads and take them from the end, which empties the list from `sample`."""
    found = w22b.compare_second_wording(orders, prune, paper, second, sample)
    for place, (order, small) in enumerate(zip(orders, found["one wording"], strict=True)):
        others = [head for head in order if head not in small]
        shuffled, larger = sample(others, len(others)), list(small)
        while len(larger) < len(found["both wordings"][place]):
            larger.append(shuffled.pop())
        found["random heads"][place] = tuple(larger)
    return found


def with_sorted_heads(orders, prune, paper, second, sample):
    """The same population in a different order. This can change the draw with a fixed seed."""
    return w22b.compare_second_wording(
        orders, prune, paper, second, lambda options, n: sample(sorted(options), n)
    )


@pytest.mark.parametrize(
    "answer", [w22b.compare_second_wording, with_loops, with_a_shuffle, with_sorted_heads]
)
def test_check_accepts_correct_answers(answer):
    w22b.check(answer)


def drop_last_option(orders, prune, paper, second, sample):
    def pick(options, count):
        return sample(options[:-1] if count < len(options) else options, count)

    return w22b.compare_second_wording(orders, prune, paper, second, pick)


def reintroduce_second(orders, prune, paper, second, sample):
    """Use the second sentence to rule out one head before drawing."""

    def pick(options, count):
        ranked = sorted(options, key=lambda h: second((h,)), reverse=True)
        return sample(ranked[:-1] if count < len(options) else ranked, count)

    return w22b.compare_second_wording(orders, prune, paper, second, pick)


def keep_best(orders, prune, paper, second, sample):
    """Offer the whole pool, then favor good scores among the sampled heads."""

    def pick(options, count):
        drawn = sample(options, min(count + 1, len(options)))
        return sorted(drawn, key=lambda h: second((h,)), reverse=True)[:count]

    return w22b.compare_second_wording(orders, prune, paper, second, pick)


def order_by_second(orders, prune, paper, second, sample):
    """Same pool and uniform, but the second sentence changes which heads a fixed seed gives."""

    def pick(options, count):
        return sample(sorted(options, key=lambda h: second((h,))), count)

    return w22b.compare_second_wording(orders, prune, paper, second, pick)


def shrink(orders, prune, paper, second, sample):
    found = w22b.compare_second_wording(orders, prune, paper, second, sample)
    for i, wanted in enumerate(found["both wordings"]):
        if len(found["one wording"][i]) > len(wanted):
            found["random heads"][i] = sample(found["one wording"][i], len(wanted))
    return found


def but(name, change):
    """The right answer, except for one of the four lists."""

    def answer(orders, prune, paper, second, sample):
        found = w22b.compare_second_wording(orders, prune, paper, second, sample)
        return {**found, name: change(orders, prune, paper, second, sample, found)}

    return answer


def in_turn(orders, prune, paper, second, sample, found):
    kept = zip(orders, found["one wording"], strict=True)
    return [prune([head for head in order if head in one], second, 0.8) for order, one in kept]


def fill(choose):
    """Another way to make the circuits larger."""

    def change(orders, prune, paper, second, sample, found):
        rows = zip(orders, found["one wording"], found["both wordings"], strict=True)
        return [
            (*small, *choose(order, small, max(0, len(wanted) - len(small)), sample))
            for order, small, wanted in rows
        ]

    return change


def others(order, small):
    return [head for head in order if head not in small]


def unlisted(order, small, count, sample):
    return sample(order, count)


def one_more(order, small, count, sample):
    return sample(others(order, small), count + 1)


def always_two(order, small, count, sample):
    return sample(others(order, small), 2 if count else 0)


def the_next(order, small, count, sample):
    return others(order, small)[:count]


def sorted_shuffle(order, small, count, sample):
    rest = others(order, small)
    return sorted(sample(rest, len(rest)))[:count]


def from_a_fixed_pool(order, small, count, sample):
    return sample(sorted(others(order, small))[:count], count)


def to_the_average_size(orders, prune, paper, second, sample, found):
    goal = round(sum(map(len, found["both wordings"])) / len(orders))
    return [
        (*small, *sample(others(order, small), max(0, goal - len(small))))
        for order, small in zip(orders, found["one wording"], strict=True)
    ]


def from_both_wordings(orders, prune, paper, second, sample, found):
    """The second sentence has chosen all of these heads."""
    return [
        (*small, *sample(others(wanted, small), max(0, len(wanted) - len(small))))
        for small, wanted in zip(found["one wording"], found["both wordings"], strict=True)
    ]


def without_a_floor(orders, prune, paper, second, sample, found):
    rows = zip(orders, found["one wording"], found["both wordings"], strict=True)
    return [
        (*small, *sample(others(order, small), len(wanted) - len(small)))
        for order, small, wanted in rows
    ]


def from_scratch(orders, prune, paper, second, sample, found):
    """As many heads as in "both wordings", but none of them chosen in the paper's sentence."""
    return [sample(order, len(wanted)) for order, wanted in zip(orders, found["both wordings"])]


def rank(cost, size="both wordings"):
    """Another way to choose the heads without pruning."""

    def change(orders, prune, paper, second, sample, found):
        heads = sorted(orders[0])

        def without(head, score=paper):
            return score(tuple(other for other in heads if other != head))

        ranked = sorted(heads, key=lambda head: cost(head, without, paper, second))
        return [ranked[: len(wanted)] for wanted in found[size]]

    return change


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "average of two scores"),
        (but("one wording", lambda *a: a[-1]["both wordings"]), "at least 0.8 of the margin"),
        (but("both wordings", in_turn), "break the first promise"),
        (but("both wordings", lambda *a: a[-1]["one wording"]), "pass in `second`"),
        (drop_last_option, "every eligible head"),
        (reintroduce_second, "every eligible head"),
        (order_by_second, "second sentence changed"),
        (keep_best, "equally likely"),
        (shrink, "Keep all 3 heads"),
        (but("random heads", fill(unlisted)), "already has"),
        (but("random heads", fill(one_more)), "should then have"),
        (but("random heads", fill(always_two)), "should then have"),
        (but("random heads", to_the_average_size), "should then have"),
        (but("random heads", fill(the_next)), "with `sample`"),
        (but("random heads", fill(sorted_shuffle)), "same extra heads"),
        (but("random heads", fill(from_a_fixed_pool)), "every eligible head"),
        (but("random heads", lambda *a: a[-1]["both wordings"]), "get from `paper`"),
        (but("random heads", from_both_wordings), "second sentence can set the size"),
        (but("random heads", without_a_floor), "leave that one as it is"),
        (but("random heads", from_scratch), "get from `paper`"),
        (but("single removal", rank(lambda h, w, p, s: -w(h))), "cost least"),
        (but("single removal", rank(lambda h, w, p, s: -p((h,)))), "keeps alone"),
        (but("single removal", rank(lambda h, w, p, s: -abs(1 - w(h)))), "raises the score"),
        (but("single removal", rank(lambda h, w, p, s: w(h, s))), "in `paper`"),
        (but("single removal", rank(lambda h, w, p, s: w(h), "one wording")), "as large as"),
        (lambda *a: None, "Return a dictionary"),
        (but("one wording", lambda *a: []), "one circuit per order"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w22b.check(mistake)


# The comparison


class Invented:
    """Every prompt has a margin of 1. A circuit is one head, and its place says what it keeps."""

    def __init__(self, change: float) -> None:
        self.change = change  # what the second half of the prompts loses

    def margins(self, kept):
        if len(kept) > 1:
            return torch.ones(48)
        share = kept[0][1] / 10 + 0.01 + 0.1 * torch.linspace(-1, 1, 24)
        return torch.stack([share, share - self.change], 1).flatten()

    def halves(self, kept):
        raise NotImplementedError("The judge splits the margins itself.")


def judged(circuits, **changes):
    tests = {name: Invented(change) for name, change in changes.items()}
    second = torch.arange(48) % 2 == 1
    found = {name: circuits for name in w22b.RECIPES}
    return w22b.judge(found, tests, gpt2.CANDIDATES, second, draws=500)


def test_the_judge_looks_at_both_halves_and_keeps_the_pairs():
    circuits = [((7, place),) for place in range(15)]  # they keep 1% to 141%
    for row in judged(circuits, easy=0.0, hard=0.25).values():
        # At least 80%: from 0.81 up in "easy", and from 1.11 up in "hard".
        assert row["at least 80%"]["mean"] == pytest.approx((7 + 4) / 30)
        # Up to 120%: 0.81 to 1.11 in "easy". In "hard", only 1.11, with 0.86 in the other half.
        assert row["80% to 120%"]["mean"] == pytest.approx((4 + 1) / 30)
        for measure in w22b.MEASURES:
            low, high = row[measure]["interval"]
            assert low < row[measure]["mean"] < high
            # The same circuits under two names differ by nothing, whatever we draw.
            assert row[measure]["ahead of both wordings"] == {"mean": 0, "interval": [0, 0]}


def test_the_interval_covers_the_prompts():
    """One circuit for all orders: only the prompts can move the result."""
    row = judged([((7, 8),)] * 16, even=0.0)["one wording"]
    low, high = row["distance"]["interval"]
    assert row["distance"]["mean"] == pytest.approx(0.19, abs=1e-6)
    assert 0.02 < high - low < 0.1


@torch.no_grad()
def test_the_task_needs_the_candidates_in_every_sentence(model):
    pruning, calibration = gpt2.deal(12, 12, seed=1)
    for wording in w22b.WORDINGS.values():
        circuit = gpt2.Circuit(pruning, calibration, wording)
        assert circuit.score(gpt2.CANDIDATES) == pytest.approx(1, abs=1e-4)
        assert circuit.halves(gpt2.CANDIDATES) == pytest.approx([1, 1], abs=1e-4)
        assert circuit.score(()) < w22b.BAR / 2  # without the 17 heads, the margin is gone
        assert circuit.batch.clean.mean() > 0.8  # GPT-2 can do the task in this sentence


def test_a_small_run_keeps_its_promises(model):
    result = w22b.experiment(orders=2, count=8)
    recipes = result["recipes"]
    assert set(recipes) == set(w22b.RECIPES)
    assert set(recipes["one wording"]["kept"]) == set(w22b.WORDINGS) - {"paper", "third"}
    ranked = list(result["cost alone"])
    for small, wanted, larger, single in zip(
        *(recipes[name]["circuits"] for name in w22b.RECIPES), strict=True
    ):
        assert set(small) <= set(larger)
        assert len(larger) == max(len(small), len(wanted))
        assert set(single) == set(ranked[: len(wanted)])
    assert w22b.draw(core.readable(result)).axes
    pruning, _, _, calibration = gpt2.deal(8, 8, 8, 8, seed=w22b.SEED)
    names = recipes["both wordings"]["circuits"][0]
    kept = [(int(layer), int(head)) for layer, head in (name.split(".") for name in names)]
    for name in ("paper", "third"):
        assert min(gpt2.Circuit(pruning, calibration, w22b.WORDINGS[name]).halves(kept)) >= w22b.BAR


# The saved results


def guide() -> str:
    """The second exercise of W22, on one line, with plain minus signs."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    week = next(part for part in re.split(r"(?m)^## ", text) if part.startswith("W22"))
    return " ".join(week.split("### Second exercise")[1].split()).replace("\N{MINUS SIGN}", "-")


def test_guide_shows_the_real_sentences():
    text = guide()
    for name in ("work", "saw", "call"):
        sentence = gpt2.Item(("Mary", "John"), 1, "store", "book").text(w22b.WORDINGS[name])
        assert f"| {name} | *{sentence}* |" in text


def test_the_ranking_gets_the_head_that_pushes_back():
    heads = [(7, 0), (7, 1), (8, 0), (8, 1), (9, 0)]
    worth = dict(zip(heads, (0.3, 0.5, -0.4, 0.2, -0.1), strict=True))
    both = [((7, 0), (7, 1)), ((7, 0), (7, 1), (8, 1))]
    found = w22b.with_a_brake(
        both, heads[::-1], lambda kept: 0.5 + sum(worth[head] for head in kept)
    )
    assert found == {
        w22b.SWAPPED: [((7, 1), (8, 0)), ((7, 0), (7, 1), (8, 0))],
        w22b.ONE_MORE: [((7, 0), (7, 1), (8, 0)), ((7, 0), (7, 1), (8, 0), (8, 1))],
        w22b.EITHER_WAY: [((7, 1), (8, 0)), ((7, 0), (7, 1), (8, 0))],
    }


def test_guide_reproduces_the_random_controls():
    """Replay only the seeded draws, using the saved one- and two-wording circuits."""
    result = core.saved("W22b")
    rng = random.Random(0)
    heads = [f"{layer}.{head}" for layer, head in gpt2.CANDIDATES]
    orders = [rng.sample(heads, len(heads)) for _ in range(result["orders"])]
    recipes = result["recipes"]
    for order, small, wanted, control in zip(
        orders, *(recipes[name]["circuits"] for name in w22b.RECIPES[:3]), strict=True
    ):
        eligible = [head for head in order if head not in small]
        extra = rng.sample(eligible, max(0, len(wanted) - len(small)))
        assert sorted(control) == sorted([*small, *extra])
        assert len(control) == len(wanted)  # true for all 16 orders in this run


def test_the_first_printout_leaves_the_second_question_open():
    result = core.saved("W22b")
    first, second = w22b.summary(result), w22b.second_summary(result)
    for spoiler in ("120%", "distance", f"head {w22b.AGAINST}"):
        assert spoiler not in first and spoiler in second
    cells = {cell.id: cell.source for cell in build_notebooks.notebook(solved=False).cells}
    assert "show(w22b, w22b_result)" in cells["W22b-run"]
    assert cells["W22b-debrief"].endswith("Which recipe wins this time?")
    assert cells["W22b-again-run"] == "print(w22b.second_summary(w22b_result))"
    # `show` makes the result readable once more. That must not change it.
    assert core.readable(result) == result


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W22b"), guide()
    recipes = result["recipes"]
    least, both_ends, _ = (
        {name: 100 * row[measure]["mean"] for name, row in recipes.items()}
        for measure in w22b.MEASURES
    )

    def ahead(name):
        """How many points a recipe is ahead of "both wordings", with the interval."""
        lead = recipes[name]["at least 80%"]["ahead of both wordings"]
        return [100 * value for value in (lead["mean"], *lead["interval"])]

    behind, low, high = (-value for value in ahead("random heads"))
    lead, *ends = ahead("single removal")
    with_the_head = sum(w22b.AGAINST in one for one in recipes["both wordings"]["circuits"])
    checks = result["orders"] * len(recipes["both wordings"]["kept"])
    joint, random_passes = (
        sum(min(halves) >= w22b.BAR for rows in recipes[name]["kept"].values() for halves in rows)
        for name in ("both wordings", "random heads")
    )
    quotes = [
        (
            f"pass {least['both wordings']:.0f}% of the tests, with one wording only "
            f"{least['one wording']:.0f}%"
        ),
        f"matches the size of the two-wording circuit in all {result['orders']} orders",
        f"Adding random heads gets us to {least['random heads']:.0f}%",
        f"a gap of {joint - random_passes} passes out of {checks}",
        f"{behind:.0f} points, with a 95% interval from {high:.0f} to {low:.0f}",
        f"The winner is the ranking, with {least['single removal']:.0f}%",
        f"{lead:.0f} points ahead of both wordings ({ends[0]:.0f} to {ends[1]:.0f})",
        (
            f"Both wordings, with {both_ends['both wordings']:.0f}%. Random heads get "
            f"{both_ends['random heads']:.0f}%, one wording {both_ends['one wording']:.0f}%, and the "
            f"ranking {both_ends['single removal']:.0f}%"
        ),
        f"With both wordings, {with_the_head} of {result['orders']} circuits keep it",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert result["cost alone"][w22b.AGAINST] < 0  # Removing it alone raises the paper score.
    assert not any(w22b.AGAINST in one for one in recipes["single removal"]["circuits"])
    # "some keep more than twice its margin"
    assert max(max(halves) for halves in recipes["single removal"]["kept"]["new"]) > 2


def test_guide_recounts_the_two_changes_to_the_ranking():
    result, text = core.saved("W22b"), guide()
    later = result["with a head that pushes back"]
    both = result["recipes"]["both wordings"]
    costs = result["cost alone"]
    ranked = sorted(costs, key=costs.__getitem__, reverse=True)
    assert ranked[-1] == w22b.AGAINST
    assert costs[ranked[-1]] < costs[ranked[-2]]
    assert (
        f"raises the score in the paper's sentence by {-100 * costs[w22b.AGAINST]:.0f} points"
        in text
    )
    checks = result["orders"] * len(both["kept"])
    printed = w22b.second_summary(result)
    for row in (result["recipes"]["single removal"], later[w22b.ONE_MORE], later[w22b.SWAPPED]):
        assert len(set(map(tuple, row["circuits"]))) == row["different"] == 3
    for name, extra in ((w22b.ONE_MORE, 1), (w22b.SWAPPED, 0)):
        row = later[name]
        for kept, target in zip(row["circuits"], both["circuits"], strict=True):
            size = len(target) + extra
            assert len(kept) == size
            assert set(kept) == {*ranked[: size - 1], w22b.AGAINST}
        # Recount each order in each sentence from the two half-margin ratios.
        pairs = [pair for wording in row["kept"].values() for pair in wording]
        assert len(pairs) == checks and all(min(pair) >= w22b.BAR for pair in pairs)
        hits = sum(max(pair) <= w22b.TOP for pair in pairs)
        assert row["80% to 120%"]["mean"] == pytest.approx(hits / checks, abs=0.0005)
        assert hits / checks > max(r["80% to 120%"]["mean"] for r in result["recipes"].values())
        assert all(max(pair) > w22b.TOP for pair in row["kept"]["new"])
        low, high = row["80% to 120%"]["ahead of both wordings"]["interval"]
        assert low < 0 < high
        change = "Adding" if extra else "Replacing the last head with"
        report = f"{hits} of {checks} checks in the band ({hits / checks:.0%})"
        assert f"{change} {w22b.AGAINST} puts {report}" in text
        assert f"{name}: new 0 of {result['orders']}" in printed
    assert f"both miss all {result['orders']} checks in the new sentence" in text
    assert "both wordings still set the size" in text


def test_guide_recap_changes_the_sentence_with_the_circuits_fixed():
    rows = {tuple(row["kept"]): row for row in core.saved("W22")["circuits"]}
    counts = [sum(row[key] >= w22b.BAR for row in rows.values()) for key in ("paper", "third")]
    recap = build_notebooks.sections()["W25"].split("### Looking back")[1]
    assert (
        f"{counts[0]} of {len(rows)} pass in the paper's sentence and {counts[1]} in the third"
        in recap
    )


def test_guide_quotes_the_longer_run():
    result, text, percent = core.saved("W22_models"), guide(), w22b.percent
    found, (least, both_ends, distance) = result["GPT-2"], w22b.MEASURES
    count = len(found) * len(w22_models.SECOND)
    assert (len(found), count) == (3, 15)

    def ahead(measure, other="single removal"):
        return w22_models.compared(found, measure, "both wordings", other)

    def mean(recipe, second, measure=least):
        rows = [every["second wordings"][second] for every in found.values()]
        return w22_models.average(rows, recipe, measure)

    rows = [row["recipes"] for every in found.values() for row in every["second wordings"].values()]

    def wins(name):
        """In how many repeats a recipe beats both wordings in both counts."""
        return sum(
            all(row[name][key] > row["both wordings"][key] for key in (least, both_ends))
            for row in rows
        )

    assert ahead(least) == [0, 0, count]  # The ranking wins the first count without 10.7, too.
    # 10.7 ranks last in each set of GPT-2 prompts.
    assert {every["ranking"]["heads"][-1] for every in found.values()} == {w22b.AGAINST}
    assert wins(w22b.ONE_MORE) == count
    for name in w22b.LATER:
        line = next(line for line in w22_models.later_lines(found) if name in line)
        assert f"Won both counts in {wins(name)} of {count}" in line
    gaps = [
        mean("both wordings", second) - mean("random heads", second) for second in w22_models.SECOND
    ]
    larger = sum(row["random heads"]["size"] > row["both wordings"]["size"] for row in rows)
    extra_band, both_band = (
        percent(sum(row[name][both_ends] for row in rows) / count)
        for name in (w22b.ONE_MORE, "both wordings")
    )
    now = mean("both wordings", "third")
    first = core.saved("W22b")["recipes"]["both wordings"][least]["mean"]
    quotes = [
        f"That gives {count} comparisons",
        f"We went back to the same {count} comparisons",
        f"larger on average than the two-wording circuit in {larger} of the {count}",
        (
            f"Both wordings beats random heads in {ahead(least, 'random heads')[0]} of them, by "
            f"{100 * sum(gaps) / len(gaps):.0f} points on average"
        ),
        f"Adding {w22b.AGAINST} beats two-wording pruning on both counts in all {count}",
        f"Swapping it in at equal size does so in {wins(w22b.SWAPPED)}",
        f"loses to two-wording pruning on the first count in {ahead(least, w22b.EITHER_WAY)[0]}",
        (
            f"Across all {count} comparisons, only {extra_band} of checks stay in the gray band "
            f"with the extra head, compared with {both_band} for two-wording pruning"
        ),
        f"both wordings now passes {percent(now)} instead of {percent(first)}",
        # A smaller distance is better.
        f"beats the original ranking in {ahead(distance)[2]} of the {count}",
        f"the ranking with the extra head in {ahead(distance, w22b.ONE_MORE)[2]} of the {count}",
    ]
    assert ahead(distance, w22b.ONE_MORE)[2] == 0
    for measure in (least, both_ends):
        behind = {
            second
            for second in w22_models.SECOND
            if mean("both wordings", second, measure) < mean("random heads", second, measure)
        }
        assert behind == {"work"}
    quotes.append("With *work*, both wordings trails random heads on both pass rates")
    there = [every["second wordings"]["third"] for every in result["SmolLM2"].values()]
    recipes = ("both wordings", "random heads", "single removal", w22b.ONE_MORE, w22b.SWAPPED)
    both, others, plain, repaired, swapped = (
        percent(w22_models.average(there, name, both_ends)) for name in recipes
    )
    alone = result["circuits"]["SmolLM2"]["best head alone"]
    for row in there:
        assert all(
            row["recipes"][w22b.ONE_MORE][key] > row["recipes"]["both wordings"][key]
            for key in (least, both_ends)
        )
    quotes += [
        f"{alone['head']} alone keeps {percent(alone['kept'])} of the margin",
        f"both wordings gets {both} in the band and random heads {others}",
        (
            f"The original ranking gets {plain}. Adding the lowest-ranked head gets {repaired}, "
            f"swapping it in at equal size just {swapped}"
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
