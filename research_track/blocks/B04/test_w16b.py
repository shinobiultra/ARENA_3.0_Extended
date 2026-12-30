"""Test W16's second exercise with wrong answers, its noises, and every number in the guide."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import course_text, w16, w16_layers, w16b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w16b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_natural_noise"]


# The exercise


def right(*given):
    return w16b.natural_noise(*given)


def with_eigenvectors(elsewhere, weights, count):
    """The widest directions from the covariance, and random ones from an SVD. In a list, doubled."""
    mean = elsewhere.double().mean(0, keepdim=True)
    differences = elsewhere.double() - mean
    widest = torch.linalg.eigh(differences.T @ differences).eigenvectors[:, -count:]
    noise = 2 * torch.einsum("tws,sd->twd", weights.double(), differences)
    anywhere = torch.linalg.svd(torch.randn(count, len(widest)).double(), full_matrices=False).Vh
    return [noise, noise - noise @ widest @ widest.T, noise - noise @ anywhere.T @ anywhere]


def one_direction_at_a_time(elsewhere, weights, count):
    noise, *_ = right(elsewhere, weights, 1)
    made = [noise]
    for directions in (
        torch.pca_lowrank(elsewhere, q=min(elsewhere.shape), niter=8)[2].T[:count],
        torch.randn(count, elsewhere.shape[1]),
    ):
        left, kept = noise.clone(), []
        for one in directions:
            for other in kept:
                one = one - (one @ other) * other
            kept.append(one / one.norm())
            left -= (left @ kept[-1])[..., None] * kept[-1]
        made.append(left)
    return tuple(made)


def in_double(elsewhere, weights, count):
    return [part.double() for part in right(elsewhere, weights, count)]


@pytest.mark.parametrize(
    "answer", [w16b.natural_noise, with_eigenvectors, one_direction_at_a_time, in_double]
)
def test_check_accepts_correct_answers(answer):
    for seed in range(20):
        torch.manual_seed(seed)
        w16b.check(answer)


def second(rule):
    """The right first and third noise, next to another rule for the second."""

    def answer(elsewhere, weights, count):
        noise, _, control = right(elsewhere, weights, count)
        return noise, rule(noise, elsewhere, count), control

    return answer


def third(rule):
    def answer(elsewhere, weights, count):
        noise, widest, _ = right(elsewhere, weights, count)
        return noise, widest, rule(noise, elsewhere, count)

    return answer


def drop(noise, directions):
    return noise - (noise @ directions.T) @ directions


def test_check_accepts_a_seeded_random_basis():
    def seeded(noise, elsewhere, count):
        width = elsewhere.shape[1]
        draws = torch.randn(width, width, generator=torch.Generator().manual_seed(0))
        return drop(noise, torch.linalg.qr(draws).Q.T[:count])

    w16b.check(third(seeded))


def directions_of(elsewhere):
    return w16b.widest_directions(elsewhere, min(elsewhere.shape))


def random_vectors(noise, count):
    return torch.randn(count, noise.shape[-1])


def some_rows(directions, count):
    """Random rows, but never the first one, so they can't be the widest ones by accident."""
    return directions[1 + torch.randperm(len(directions) - 1)[:count]]


def mixtures_of_states(elsewhere, count):
    """Directions that look random, but lie where the states differ most."""
    differences = elsewhere - elsewhere.mean(0)
    return torch.linalg.qr((torch.randn(count, len(elsewhere)) @ differences).T).Q.T


def random_states(elsewhere, count):
    return torch.linalg.qr(elsewhere[torch.randperm(len(elsewhere))[:count]].T).Q.T


def first_states(elsewhere, count):
    return torch.linalg.qr((elsewhere - elsewhere.mean(0))[:count].T).Q.T


def positive_draws(noise, elsewhere, count):
    directions = torch.linalg.qr(torch.rand(elsewhere.shape[1], count)).Q.T
    return drop(noise, directions)


def single_coordinates(noise, elsewhere, count):
    left = noise.clone()
    left[..., elsewhere.var(0).topk(count).indices] = 0
    return left


def changes_its_input(elsewhere, weights, count):
    answer = right(elsewhere, weights, count)
    elsewhere -= elsewhere.mean(0)
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Subtract the average of `elsewhere`"),
        (second(lambda noise, *_: noise), "Nothing is missing from your second"),
        (
            second(lambda n, e, c: n @ directions_of(e)[:c].T @ directions_of(e)[:c]),
            "Take it away instead",
        ),
        (second(lambda n, e, c: drop(n, directions_of(e)[-c:])), "narrowest"),
        (
            second(lambda n, e, c: drop(n, torch.linalg.svd(e, full_matrices=False).Vh[:c])),
            "Subtract the average before you look",
        ),
        (second(single_coordinates), "Don't just take out single coordinates"),
        (second(lambda n, e, c: drop(n, directions_of(e)[: c + 1])), "exactly `count`"),
        (second(lambda n, e, c: drop(n, directions_of(e)[: c - 1])), "should lose its part"),
        (third(lambda noise, *_: noise), "Nothing is missing from your control"),
        (third(lambda n, e, c: drop(n, directions_of(e)[:c])), "not the widest ones again"),
        (third(lambda n, e, c: drop(n, directions_of(e)[-c:])), "are rows of `Vh`"),
        (third(lambda n, e, c: drop(n, directions_of(e)[c : 2 * c])), "are rows of `Vh`"),
        (third(lambda n, e, c: drop(n, some_rows(directions_of(e), c))), "are rows of `Vh`"),
        (third(lambda n, e, c: drop(n, torch.eye(n.shape[-1])[:c])), "only loses single"),
        (third(lambda n, e, c: drop(n, some_rows(torch.eye(n.shape[-1]), c))), "only loses single"),
        (third(lambda n, e, c: drop(n, mixtures_of_states(e, c))), "follows the states"),
        (third(lambda n, e, c: drop(n, random_states(e, c))), "follows the states"),
        (third(lambda n, e, c: drop(n, first_states(e, c))), "follows the states"),
        (third(positive_draws), "all ones"),
        (
            third(lambda n, e, c: drop(n, torch.linalg.qr(random_vectors(n, c + 1).T).Q.T)),
            "as many directions",
        ),
        (third(lambda n, e, c: drop(n, random_vectors(n, c))), "length 1"),
        (lambda *given: right(*given)[:2], "Return three tensors"),
        (lambda *given: [part.mean(1) for part in right(*given)], "one push per word"),
        (lambda e, w, c: right(e, w.abs(), c), "one weight per state"),
        (changes_its_input, "changed `elsewhere`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    torch.manual_seed(0)
    with pytest.raises(AssertionError, match=message):
        w16b.check(mistake)


# The experiment


@pytest.fixture(scope="module")
def states():
    try:
        dictionaries.dictionary(768)
        return dictionaries.states_before_dictionary(course_text.windows(8))
    except OSError:
        pytest.skip("GPT-2 or its dictionaries are not in the local cache")


def test_natural_noise_varies_like_real_states(states):
    """Many mixtures have the covariance of the states that they mix. Even noise doesn't."""
    elsewhere = states[4:, 1:].flatten(0, 1)
    noises = w16b.pushes(w16b.natural_noise, elsewhere, (8, 127), counts=(3,))
    others = elsewhere - elsewhere.mean(0)
    largest = others.square().mean(0).topk(20).indices
    natural = noises[w16b.NATURAL].flatten(0, 1) / len(others) ** 0.5
    assert_close(natural[:, largest].std(0), others[:, largest].std(0), atol=0, rtol=0.2)
    widest = w16b.widest_directions(elsewhere, 3)
    share = {name: w16b.share_along(noise, widest) for name, noise in noises.items()}
    real = w16b.share_along(others, widest)
    assert share[w16b.NATURAL] == pytest.approx(real, rel=0.1)
    assert share[w16b.EVEN] < 0.01 < real
    assert share[w16b.WIDEST.format(3)] < 1e-6
    assert share[w16b.ANYWHERE.format(3)] == pytest.approx(share[w16b.NATURAL], rel=0.05)


@torch.no_grad()
def test_every_push_has_the_distance_and_length_of_the_copy(states):
    words, elsewhere = states[:2, 1:], states[4:, 1:].flatten(0, 1)
    found = dictionaries.dictionary(768)
    for noise in w16b.pushes(w16b.natural_noise, elsewhere, (2, 127), counts=(10,)).values():
        copy, push = w16.copy_and_control(words, *found, noise)
        for start in (words, found.center):
            lengths = ((part - start).norm(dim=-1) for part in (push, copy))
            assert_close(*lengths, atol=2e-2, rtol=1e-3)


def test_the_ratio_keeps_its_pairs():
    """A push that always does half the damage gives 2, without any doubt."""
    damage = torch.tensor([0.1, 0.4, 0.2, 0.9])
    found = w16.ratio(damage, damage / 2)
    assert found["mean"] == pytest.approx(2)
    assert found["interval"] == pytest.approx([2, 2])
    assert found["copy is worse in"] == 4


def test_labels_move_apart():
    placed = w16b.apart([0.5, 0.52, 0.1], 0.1)
    assert placed[1] - placed[0] == pytest.approx(0.1)
    assert placed[2] == pytest.approx(0.1)


@torch.no_grad()
def test_other_layers_start_where_gpt2_would(states):
    """The states after 8 blocks are the ones above, and their own copy changes nothing."""
    every = w16_layers.every_state(course_text.windows(2))
    assert len(every) == core.LAYERS + 1
    assert_close(every[8], states[:2], atol=1e-3, rtol=1e-4)
    ends = [w16_layers.finish(every[layer], layer) for layer in (0, 8, 11)]
    for end in ends[1:]:
        assert_close(end.log_softmax(-1), ends[0].log_softmax(-1), atol=5e-3, rtol=1e-3)
    damage = w16_layers.Damage(every[11], 11)
    assert damage(every[11][:, 1:]).abs().max() < 1e-6


# The guide


def guide() -> str:
    """W16's second exercise."""
    sections = re.split(r"(?m)^## ", README)
    text = next(part for part in sections if part.startswith("W16")).split("### Bonus")[0]
    return text.partition("### Second exercise")[2]


def ratio(row):
    low, high = row["interval"]
    return f"{row['mean']:.2f} [{low:.2f}, {high:.2f}]"


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W16b"), guide()
    rows, copy = result["pushes"], result["copy"]
    natural, widest = rows[w16b.NATURAL], w16b.WIDEST.format(w16b.MAIN)
    fair = result["random directions that hold as much"]
    few, many = (w16b.ANYWHERE.format(count) for count in (w16b.MAIN, fair))
    names = {
        "Even noise": w16b.EVEN,
        "Natural noise": w16b.NATURAL,
        f"Natural noise without {w16b.MAIN} random directions": few,
        f"Natural noise without {fair} random directions": many,
        f"Natural noise without its {w16b.MAIN} widest directions": widest,
    }
    key, lost = "share along the widest", result["share of the noise that is lost"]

    def cells(row):
        return (
            f"{w16.spread(row['damage'])} | {ratio(row['copy over push'])} | "
            f"{w16b.percent(row['next word changes']['mean'])} | "
            f"{ratio(row['copy over push, next word'])}"
        )

    def more_words(name):
        return rows[name]["copy over push, next word"]

    quotes = [
        *(f"| {label} | {cells(rows[name])} |" for label, name in names.items()),
        f"`elsewhere` is `[{result['states elsewhere']}, 768]`",
        (
            f"The copy costs {copy['damage']['mean']:.3f} and changes "
            f"{w16b.percent(copy['next word changes']['mean'])}."
        ),
        f"more next words, in {more_words(widest)['copy is worse in']} of {result['texts']} texts",
        (
            f"in {result['texts'] - natural['copy over push']['copy is worse in']} of "
            f"{result['texts']} texts"
        ),
        (
            f"Ten random directions hold {100 * lost[few]:.0f}% of the noise, and the 10 widest "
            f"hold {100 * lost[widest]:.0f}%"
        ),
        f"takes out {fair} random ones",
        f"{100 * rows[widest][key]:.0f}% of the filtered push lies along the 10 widest",
        f"and {100 * copy[key]:.0f}% of the copy's error",
    ]
    assert abs(lost[many] - lost[widest]) < 0.01
    # As often as the natural push, and more often than the push without the widest directions.
    low, high = more_words(w16b.NATURAL)["interval"]
    assert low < 1 < high and more_words(widest)["interval"][0] > 1
    low, high = rows[widest]["copy over push"]["interval"]
    assert low < 1 < high
    drops = [natural["damage"]["mean"] - rows[name]["damage"]["mean"] for name in (many, widest)]
    assert 0.3 < drops[0] / drops[1] < 0.45  # less than half as much
    assert not [quote for quote in quotes if quote not in text]
    assert core.saved("W16")["stand-ins"][w16.COPY]["divergence"] == copy["damage"]
    words = {name: word.strip() for name, word in result["example"]["next word"].items()}
    assert words[w16.OWN] == words[w16b.EVEN] == "2012" and words[w16.COPY] == "2010"


def test_guide_quotes_the_other_layers():
    layers, text = core.saved("W16_layers")["layers"], guide()
    less = sum(row["copy over push"][w16b.NATURAL]["interval"][1] < 1 for row in layers.values())
    earlier = layers["8"]["state from so many blocks earlier"]["2"]["mean"]
    quotes = f"it does less in {less} of {len(layers)}", f"That costs {earlier:.3f}"
    assert not [quote for quote in quotes if quote not in text]
    natural = [row["copy over push"][w16b.NATURAL]["interval"] for row in layers.values()]
    assert all(row["copy over push"][w16b.EVEN]["interval"][0] > 1 for row in layers.values())
    assert sum(low < 1 < high for low, high in natural) == len(layers) - less


def test_the_saved_results_can_be_drawn():
    assert w16b.draw(core.saved("W16b")).axes
    assert w16_layers.draw(core.saved("W16_layers")).axes
