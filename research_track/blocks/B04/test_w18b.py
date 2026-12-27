"""Test W18's second exercise with wrong answers, planted features, and every number in the guide."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
pytest.importorskip("scipy")
from torch.testing import assert_close

from . import course_text, w18, w18_layers, w18b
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


def with_a_loop_over_columns(ours, neighbors, distractors, fit):
    """Join everything first, and pick the columns. Return floats in a tuple."""
    train, test = torch.arange(len(ours)).tensor_split([len(ours) // 2])
    every = torch.hstack([neighbors, distractors])
    scores = []
    for columns in ([0], [0, 1, 2, 3], [0, 4, 5, 6]):
        weights = fit(every[train][:, columns], ours[train])
        guess = torch.einsum("wp,p->w", every[test][:, columns], weights)
        variance = ours[test].var(correction=0)
        scores.append(float(1 - (ours[test] - guess).square().mean() / variance))
    return tuple(scores)


def as_one_tensor(ours, neighbors, distractors, fit):
    return torch.stack(right(ours.double(), neighbors.double(), distractors.double(), fit))


@pytest.mark.parametrize("answer", [w18b.rebuild, with_a_loop_over_columns, as_one_tensor])
def test_check_accepts_correct_answers(answer):
    w18b.check(answer)


def with_words(trained, scored):
    """The right scores on other words."""

    def answer(ours, neighbors, distractors, fit):
        half = len(ours) // 2
        first, second = trained(half), scored(half)
        rows = []
        for parts in (neighbors[:, :1], neighbors, torch.cat([neighbors[:, :1], distractors], 1)):
            weights = fit(parts[first], ours[first])
            unseen = ours[second]
            missed = (unseen - parts[second] @ weights).square().sum()
            rows.append(1 - missed / (unseen - unseen.mean()).square().sum())
        return rows

    return answer


def first_half(half):
    return slice(None, half)


def second_half(half):
    return slice(half, None)


def all_words(half):
    return slice(None)


def spread_from_zero(ours, neighbors, distractors, fit):
    half = len(ours) // 2
    rows = []
    for parts in (neighbors[:, :1], neighbors, torch.cat([neighbors[:, :1], distractors], 1)):
        missed = (ours[half:] - parts[half:] @ fit(parts[:half], ours[:half])).square().sum()
        rows.append(1 - missed / ours[half:].square().sum())
    return rows


def distractors_alone(ours, neighbors, distractors, fit):
    half = len(ours) // 2
    weights = fit(distractors[:half], ours[:half])
    unseen = ours[half:]
    missed = (unseen - distractors[half:] @ weights).square().sum()
    alone = 1 - missed / (unseen - unseen.mean()).square().sum()
    return [*right(ours, neighbors, distractors, fit)[:2], alone]


def own_least_squares(ours, neighbors, distractors, fit):
    return right(ours, neighbors, distractors, lambda parts, y: torch.linalg.lstsq(parts, y)[0])


def changes_its_input(ours, neighbors, distractors, fit):
    answer = right(ours, neighbors, distractors, fit)
    ours -= ours.mean()
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "same words that chose the weights"),
        (with_words(all_words, second_half), "has to stay unseen"),
        (with_words(second_half, first_half), "not the other way round"),
        (with_words(first_half, all_words), "Score only the second half"),
        (with_words(all_words, all_words), "Keep half of them unseen"),
        (spread_from_zero, "from its average, not from zero"),
        (distractors_alone, "nearest neighbor as company"),
        (lambda *given: [1 - one for one in right(*given)], "Subtract it from 1"),
        (lambda *given: [right(*given)[place] for place in (0, 2, 1)], "distractors third"),
        (lambda *given: right(*given)[:2], "Return three scores"),
        (own_least_squares, "Choose the weights with `fit`"),
        (
            lambda ours, near, far, fit: right(ours, near[:, 0], far, fit),
            "keeps the second dimension|too many indices",
        ),
        (lambda ours, near, far, fit: right(ours, near.roll(1, 1), far, fit), "is off"),
        (changes_its_input, "changed `ours`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises((AssertionError, IndexError), match=message):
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


def test_planted_pieces_are_found_and_noise_is_not():
    """Feature 0 has a copy, feature 1 comes in two pieces, and feature 2 is missing."""
    generator = torch.Generator().manual_seed(0)
    states = torch.zeros(4000, 60)
    fires = torch.rand(4000, 12, generator=generator) < 0.3
    states[:, :12] = torch.rand(4000, 12, generator=generator) * fires
    axis, write = torch.eye(60), torch.randn(13, 60, generator=generator)
    theirs = planted(axis[:11], write[:11])  # nobody there reads coordinate 11
    ours = planted(
        torch.stack([axis[0], axis[3] + axis[4], axis[11]]),
        torch.stack([write[0], write[3] + write[4], write[12]]),
    )
    pair = w18b.compare(ours, theirs, states)
    assert pair.twin.tolist() == [True, False, False] and pair.often.all()
    one, four, control = pair.scores(w18b.rebuild, torch.arange(3)).T
    assert one[0] > 0.99 and four[0] > 0.99
    assert one[1] < 0.6 and four[1] > 0.99 and control[1] < one[1] + 0.1
    assert max(one[2], four[2], control[2]) < 0.1


def test_distractors_fire_about_as_often():
    counts = torch.randint(1, 2000, (3000,), generator=torch.Generator().manual_seed(0))
    features = torch.arange(200, 1400).view(-1, 3)
    found = w18b.alike_in_frequency(features, counts, torch.Generator().manual_seed(1))
    assert (found != features).all()
    assert ((counts[found] - counts[features]).abs() < 80).all()


@torch.no_grad()
def test_firings_of_a_real_dictionary():
    """The same table as in the first exercise, and twins from the same rule."""
    try:
        states, run = course_text.states(4), dictionaries.dictionary(768)
    except OSError:
        pytest.skip("GPT-2 or its dictionaries are not in the local cache")
    found = w18b.firings(run, states)
    assert_close(found.table(torch.arange(768), len(states)), run.encode(states))
    pair = w18b.compare(run, run, states)
    assert pair.twin.all()
    picks = pair.counts.topk(3).indices
    scores = pair.scores(w18b.rebuild, picks)
    assert scores[:, 0].min() > 0.999  # its own copy rebuilds it


# The guide


def guide() -> str:
    """W18's second exercise."""
    sections = re.split(r"(?m)^## ", README)
    text = next(part for part in sections if part.startswith("W18")).split("### Bonus")[0]
    return text.partition("### Second exercise")[2]


def medians(row, ways=w18b.WAYS):
    return [f"{row[way]['median']:.2f}" for way in ways]


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W18b"), guide()
    groups = result["groups"]
    names = {
        w18b.TWIN: "{} with a twin",
        w18b.NO_TWIN: "{} without a twin",
        w18b.OFTEN: "{} without a twin, on 1,000 words or more",
    }
    quotes = [
        f"| {label.format(groups[name]['features'])} | {' | '.join(medians(groups[name]))} |"
        for name, label in names.items()
    ]
    alone = groups[w18b.NO_TWIN]
    mistake = core.saved("W18_layers")["other pairs"][
        "from our run to the other, scored on the same words"
    ]["groups"][w18b.NO_TWIN]
    quotes += [
        f"We call your function for {w18b.PICKS} random features",
        (
            f"Of the {alone['features']} without a twin, {w18.percent(alone[w18b.ONE])} are near "
            "misses"
        ),
        f"Another {w18.percent(alone[w18b.PIECES])} are there in pieces",
        f"The other {w18.percent(alone[w18b.MISSING])} are missing",
        f"four neighbors seem to explain {medians(mistake)[1]} for the middle feature",
        f"not {medians(alone)[1]}",
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_guide_quotes_the_other_pairs():
    text, ways = guide(), w18b.WAYS[:2]
    pairs = {
        "Our run in the other run": (
            core.saved("W18")["runs"]["family"]["share of features"],
            core.saved("W18b")["groups"],
        )
    }
    found = core.saved("W18_layers")["other pairs"]
    for label, name in {
        "The other run in ours": "from the other run to ours",
        "12,288 features in 24,576": "from 12,288 to 24,576 features",
    }.items():
        pairs[label] = found[name]["share of features with a twin"], found[name]["groups"]
    for label, (share, groups) in pairs.items():
        cells = [", ".join(medians(groups[name], ways)) for name in (w18b.TWIN, w18b.NO_TWIN)]
        assert f"| {label} | {w18.percent(share)} | {' | '.join(cells)} |" in text


def test_the_saved_results_can_be_drawn():
    assert w18b.draw(core.saved("W18b")).axes
    assert w18_layers.draw(core.saved("W18_layers")).axes
