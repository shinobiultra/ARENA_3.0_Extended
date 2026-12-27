"""Test W18's second exercise with wrong answers, planted features, and every number in the guide."""

import re
from itertools import combinations
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
pytest.importorskip("scipy")
from torch.testing import assert_close

from . import course_text, w18, w18_layers, w18_table, w18b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w18b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_rebuild"]


# The exercise


def right(*given):
    return w18b.rebuild(*given)


def with_masks(ours, parts, fit):
    """Try all 15 groups at once, sort them by size, and score only the winners. Return a tuple."""
    train, test = torch.arange(len(ours)).chunk(2)
    masks = [[place for place in range(4) if number >> place & 1] for number in range(1, 16)]
    best = {}
    for group in masks:
        weights = fit(parts[train][:, group], ours[train])
        error = float((ours[train] - parts[train][:, group] @ weights).norm())
        if len(group) not in best or error < best[len(group)][0]:
            best[len(group)] = error, group, weights
    scores = []
    for number in sorted(best):
        _, group, weights = best[number]
        guess = torch.einsum("wp,p->w", parts[test][:, group], weights)
        variance = ours[test].var(correction=0)
        scores.append(float(1 - (ours[test] - guess).square().mean() / variance))
    return tuple(scores)


def as_one_tensor(ours, parts, fit):
    return torch.tensor(right(ours.double(), parts.double(), fit))


def takes_the_last_of_equals(ours, parts, fit):
    """Also right: among groups that are equally good on the first half, any may win."""
    return right(ours, parts.flip(1), fit)


@pytest.mark.parametrize(
    "answer", [w18b.rebuild, with_masks, as_one_tensor, takes_the_last_of_equals]
)
def test_check_accepts_correct_answers(answer):
    w18b.check(answer)


def rule(trained, chosen, scored, centered=True, groups=None):
    """The right procedure on other words, or with other groups of parts."""

    def answer(ours, parts, fit):
        half = len(ours) // 2
        first, second, last = trained(half), chosen(half), scored(half)
        spread = ours[last] - ours[last].mean() if centered else ours[last]
        rows = []
        for number in range(1, 5):
            tried = []
            for group in map(list, groups(number) if groups else combinations(range(4), number)):
                weights = fit(parts[first][:, group], ours[first])
                misses = [
                    float((ours[one] - parts[one][:, group] @ weights).square().sum())
                    for one in (second, last)
                ]
                tried.append(misses)
            rows.append(1 - min(tried, key=lambda one: one[0])[1] / float(spread.square().sum()))
        return rows

    return answer


def lets_the_second_half_break_a_tie(ours, parts, fit):
    half, rows = len(ours) // 2, []
    for number in range(1, 5):
        tried = []
        for group in map(list, combinations(range(4), number)):
            left = (ours - parts[:, group] @ fit(parts[:half, group], ours[:half])).square()
            tried.append((float(left[:half].sum()), float(left[half:].sum())))
        spread = (ours[half:] - ours[half:].mean()).square().sum()
        rows.append(1 - min(tried)[1] / float(spread))
    return rows


def test_a_tie_is_broken_by_the_order_of_the_parts():
    """Parts 0 and 1 are equal on the first half, and only one of them is our feature on the second."""
    ours, noise = torch.rand(2, 80, generator=torch.Generator().manual_seed(0))
    other = torch.cat([ours[:40], noise[40:]])
    for parts, found in (((ours, other), True), ((other, ours), False)):
        score = right(ours, torch.stack([*parts, noise, noise], dim=1), w18b.fit)[0]
        assert score > 0.999 if found else score < 0.5
        leaked = lets_the_second_half_break_a_tie(
            ours, torch.stack([*parts, noise, noise], dim=1), w18b.fit
        )
        assert leaked[0] > 0.999


def first_half(half):
    return slice(None, half)


def second_half(half):
    return slice(half, None)


def all_words(half):
    return slice(None)


def grown_from_the_best(ours, parts, fit):
    half, group, rows = len(ours) // 2, [], []
    for _ in range(4):
        tried = []
        for one in set(range(4)) - set(group):
            longer = [*group, one]
            left = ours - parts[:, longer] @ fit(parts[:half, longer], ours[:half])
            tried.append((float(left[:half].square().sum()), longer, left[half:]))
        _, group, left = min(tried, key=lambda row: row[0])
        unseen = ours[half:]
        rows.append(1 - left.square().sum() / (unseen - unseen.mean()).square().sum())
    return rows


def without_silence(where):
    """Drop the words where our feature is silent, while fitting or while scoring."""

    def answer(ours, parts, fit):
        half = len(ours) // 2
        fires = ours > 0
        if where == "fitting":
            fires[half:] = True
        else:
            fires[:half] = True
        kept = [
            torch.cat([one[:half][fires[:half]], one[half:][fires[half:]]]) for one in (ours, parts)
        ]
        cut = int(fires[:half].sum())
        rows = []
        for number in range(1, 5):
            tried = []
            for group in map(list, combinations(range(4), number)):
                left = kept[0] - kept[1][:, group] @ fit(kept[1][:cut, group], kept[0][:cut])
                tried.append((float(left[:cut].square().sum()), float(left[cut:].square().sum())))
            unseen = kept[0][cut:]
            best = min(tried, key=lambda one: one[0])
            rows.append(1 - best[1] / float((unseen - unseen.mean()).square().sum()))
        return rows

    return answer


def own_least_squares(ours, parts, fit):
    return right(ours, parts, lambda some, y: torch.linalg.lstsq(some, y[:, None])[0][:, 0])


def changes_its_input(ours, parts, fit):
    answer = right(ours, parts, fit)
    ours -= ours.mean()
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "second half chose your group"),
        (rule(first_half, first_half, first_half), "same words that chose the parts"),
        (rule(all_words, all_words, second_half), "has to stay unseen. Choose"),
        (rule(second_half, second_half, first_half), "not the other way round"),
        (rule(first_half, first_half, all_words), "Score only the second half"),
        (rule(all_words, all_words, all_words), "Keep half of them unseen"),
        (rule(first_half, first_half, second_half, centered=False), "average, not from zero"),
        (
            rule(first_half, first_half, second_half, groups=lambda number: [range(number)]),
            "You took the first one, two and three",
        ),
        (grown_from_the_best, "best single part and added"),
        (lets_the_second_half_break_a_tie, "the second half chose between them"),
        (lambda *given: [1 - one for one in right(*given)], "Subtract it from 1"),
        (lambda *given: right(*given)[:2], "Return four scores"),
        (own_least_squares, "Choose the weights with `fit`"),
        (without_silence("fitting"), "is off"),
        (without_silence("scoring"), "is off"),
        (lambda *given: sorted(right(*given)), "is off"),
        (
            lambda ours, parts, fit: [fit(parts[:, 0], ours)] * 4,
            "keeps the second dimension",
        ),
        (changes_its_input, "changed `ours`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w18b.check(mistake)


# The experiment


def test_fit_finds_the_best_weights_above_zero():
    generator = torch.Generator().manual_seed(0)
    parts = torch.rand(200, 3, generator=generator) * (
        torch.rand(200, 3, generator=generator) < 0.5
    )
    assert_close(w18b.fit(parts, parts @ torch.tensor([2.0, 0, 0.5])), torch.tensor([2.0, 0, 0.5]))
    weights = w18b.fit(parts, parts @ torch.tensor([1.0, -1, 0]))
    assert weights[1] == 0 and 0 < weights[0] < 1


def planted(read, write):
    """A dictionary that reads and writes the directions we choose."""
    return dictionaries.Dictionary(read, torch.zeros(len(read)), write, torch.zeros(60))


def measured(ours, theirs, states):
    """Two dictionaries, and the table that the exercise would read for all of our features."""
    pair = w18_table.Pair(ours, theirs, states)
    found = w18_table.for_rebuilding(pair, torch.arange(len(ours.write)))
    arrays = {f"rebuild, {name}": one for name, one in found.items()}
    return pair, w18b.Table(arrays, len(states))


def some_states(seed):
    """States in which 12 of 60 coordinates are on now and then."""
    generator = torch.Generator().manual_seed(seed)
    states = torch.zeros(4000, 60)
    fires = torch.rand(4000, 12, generator=generator) < 0.3
    states[:, :12] = torch.rand(4000, 12, generator=generator) * fires
    return states, torch.eye(60), torch.randn(18, 60, generator=generator)


def test_planted_pieces_are_found_and_noise_is_not():
    """Feature 0 has a copy, feature 1 comes in two pieces, feature 2 is missing, and feature 5 has
    its pieces in its own run."""
    states, axis, write = some_states(0)
    theirs = planted(axis[:11], write[:11])  # nobody there reads coordinate 11
    ours = planted(
        torch.stack([axis[0], axis[3] + axis[4], axis[11], axis[5], axis[6], axis[5] + axis[6]]),
        torch.stack([write[0], write[3] + write[4], *write[12:15], write[13] + write[14]]),
    )
    pair, table = measured(ours, theirs, states)
    assert pair.twin.tolist() == [True] + 5 * [False] and pair.often.all()
    scores = table.scores(w18b.rebuild, torch.arange(6))
    near, own = scores[w18b.DIRECTION], scores[w18b.OWN]
    assert w18b.smallest(near)[:3].tolist() == [1, 2, 0] and near[:2, 1:].min() > 0.99
    assert w18b.smallest(own)[[0, 1, 2, 5]].tolist() == [0, 0, 0, 2]
    assert near[2].max() < 0.1 and own[5, 1] > 0.99


def test_features_that_point_elsewhere_are_found_by_when_they_fire():
    """Our feature 0 fires like their feature 5, which writes another direction."""
    states, axis, write = some_states(1)
    pair, table = measured(planted(axis[5:11], write[12:]), planted(axis[:12], write[:12]), states)
    assert pair.alike(torch.tensor([0])).argmax() == 5
    scores = table.scores(w18b.rebuild, torch.tensor([0]))
    assert 5 not in pair.parts(torch.tensor([0]))[w18b.DIRECTION]
    assert w18b.kinds(scores)[w18b.ALIKE] == 1 and scores[w18b.FIRING][0, 0] > 0.99


@pytest.mark.parametrize("words", [13, course_text.COUNT * course_text.LENGTH])
def test_moved_errors_stay_in_their_half(words):
    source = torch.arange(words)
    moved = w18_table.move_errors(source[:, None])[:, 0]
    assert_close(moved.sort().values, source)
    assert (moved != source).all()
    assert_close(moved < words // 2, source < words // 2)
    if words == course_text.COUNT * course_text.LENGTH:
        assert_close(moved % course_text.LENGTH, source % course_text.LENGTH)


def test_moving_errors_needs_two_words_per_half():
    with pytest.raises(ValueError, match="at least two words"):
        w18_table.move_errors(torch.arange(3))


def test_late_errors_cannot_change_the_scale():
    """Only late words have a copy error. The first half therefore fits a scale of exactly one."""
    axis = torch.eye(60)
    ours = planted(axis[:6], axis[:6])
    write = axis[:6].clone()
    write[1] += axis[0]  # whenever feature 1 fires, it also writes to coordinate 0
    theirs = planted(axis[:6], write)
    states = torch.zeros(12, 60)
    states[:, 0] = torch.arange(1, 7).repeat(2)
    states[6:, 1] = 1

    found = w18_table.read_from_copies(ours, theirs, states, torch.tensor([0]))
    # Each late prediction errs by one, irrespective of how we permute those six errors.
    target = states[6:, 0]
    expected = 1 - len(target) / (target - target.mean()).square().sum()
    assert_close(found[w18b.MOVED][0], expected)


def test_reading_from_whole_copies():
    """The other run writes the same states along turned directions. So it has no twin of ours, but
    its copy is perfect. A run that never reads our feature loses it."""
    states, axis, _ = some_states(2)
    turned = torch.linalg.qr(torch.randn(60, 60, generator=torch.Generator().manual_seed(0))).Q
    ours, both = planted(axis[:12], axis[:12]), torch.cat([turned, -turned])
    for theirs, kept in ((planted(both, both), True), (planted(axis[1:12], axis[1:12]), False)):
        found = w18_table.read_from_copies(ours, theirs, states, torch.arange(1))
        assert found[w18b.OWN_COPY] > 0.999 and found[w18b.WITHOUT] <= 0.01
        assert found[w18b.OWN_REST] > 0.999  # its neighbors write other coordinates
        assert (found[w18b.THEIR_COPY] > 0.999) == kept
        assert (found[w18b.MOVED] > 0.999) == kept  # no error, so nothing to move
        assert found[w18b.THEIR_REST] < 0.99  # the four nearest did a part of the work
        assert not measured(ours, theirs, states)[0].twin[0]
    assert 0 < found[w18b.MOVED] < 0.9  # an error that has nothing to do with the word does less
    ours, theirs = torch.cat([axis[3:4] + axis[4:5], axis[20:24]]), planted(axis[:12], axis[:12])
    found = w18_table.read_from_copies(planted(ours, ours), theirs, states, torch.arange(1))
    assert found[w18b.THEIR_COPY] > 0.999 and found[w18b.THEIR_REST] <= 0.01


def test_smallest_number_of_parts():
    scores = torch.tensor([[0.6, 0.4, 0.7, 0.7], [0.1, 0.5, 0.2, 0.6], [0.1, 0.2, 0.3, 0.4]])
    assert w18b.smallest(scores).tolist() == [1, 2, 0]
    shares = dict(zip(w18b.KINDS, (0.158, 0.083, 0.064, 0.695), strict=True))
    assert w18b.of_a_hundred(shares) == [16, 8, 6, 70]


@torch.no_grad()
def test_firings_of_a_real_dictionary():
    """The same table as in the first exercise, and twins from the same rule."""
    try:
        states, run = course_text.states(4), dictionaries.dictionary(768)
    except OSError:
        pytest.skip("GPT-2 or its dictionaries are not in the local cache")
    found = w18_table.firings(run, states)
    assert_close(found.table(torch.arange(768), len(states)), run.encode(states))
    pair, table = measured(run, run, states)
    assert pair.twin.all()
    picks = pair.fired[0].counts(768).topk(3).indices
    scores = table.scores(w18b.rebuild, picks)
    assert scores[w18b.DIRECTION][:, 0].min() > 0.999  # its own copy rebuilds it
    assert (pair.alike(picks).argmax(1) == picks).all()
    assert (pair.parts(picks)[w18b.OWN] != picks[:, None]).all()


# The guide


def guide() -> str:
    """W18's second exercise."""
    sections = re.split(r"(?m)^## ", README)
    text = next(part for part in sections if part.startswith("W18")).split("### Bonus")[0]
    return text.partition("### Second exercise")[2]


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W18b"), guide()
    groups = result["groups"]
    alone, twins = groups[w18b.NO_TWIN], groups[w18b.TWIN]

    def cells(name):
        return " | ".join(map(str, w18b.of_a_hundred(groups[name]["kinds"])))

    whole = result["missing, read from a whole copy"][w18b.NO_TWIN]
    total = whole["features"]
    there, rest, own, own_rest, without, moved = (
        whole["copies"][name]["at least half"] for name in w18b.COPIES
    )
    lost = w18b.of_a_hundred(groups[w18b.STRONG]["kinds"])[-1]
    seen = result["without a twin, scored on the first half"]
    one, few, alike, missing = w18b.of_a_hundred(alone["kinds"])
    bars = [w18.percent(row["missing at"][at]) for row in (alone, twins) for at in ("0.3", "0.7")]
    quotes = [
        f"We call your function for {w18b.PICKS} random features",
        f"If none of your scores reaches {w18b.HALF}",
        f"| Without a twin | {one} | {few} | {alike} | **{missing}** |",
        f"| … that fire strongly | {cells(w18b.STRONG)} |",
        f"| With a twin | {cells(w18b.TWIN)} |",
        f"| … that fire weakly | {cells(w18b.WEAK)} |",
        f"such features without a twin, the other run can rebuild {100 - lost}",
        f"Take the {total} missing features without a twin",
        f"Now {round(total * there)} of {total} ({w18.percent(there)}) clear the bar",
        f"our own copy works for {w18.percent(own)}, or {w18.percent(without)} if we hold",
        f"Now {round(total * moved)} of {total} ({w18.percent(moved)}) clear the bar",
        f"Only {w18.percent(rest)} clear the bar",
        f"compare {missing} with {w18b.of_a_hundred(twins['kinds'])[-1]}, not with 0",
        f"enough for {bars[0]} of the features without a twin, and at 0.7 for {bars[1]}",
        f"With a twin, it's {bars[2]} and {bars[3]}",
        f"only {w18b.of_a_hundred(seen['kinds'])[-1]} of 100 would seem to be missing",
        "the score drops from {:.2f} to {:.2f}".format(*result["on model"]["scores"]),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert result["on model"]["scores"][0] >= w18b.HALF
    # The whole-copy comparison is restricted to the missing features without a twin.
    count = alone["features"] * alone["kinds"][w18b.MISSING]
    assert total == pytest.approx(count, abs=0.5)
    assert rest < there and moved < there and without < own and own_rest > there


def test_the_feature_on_model_is_the_one_from_the_first_exercise():
    shown = core.saved("W18")["example"]
    assert "‹ model›" in shown["text"]
    assert shown["some of them"][0]["feature"] == core.saved("W18b")["on model"]["feature"]


def test_the_saved_results_can_be_drawn():
    assert w18b.draw(core.saved("W18b")).axes
    assert w18_layers.draw(core.saved("W18_layers")).axes
