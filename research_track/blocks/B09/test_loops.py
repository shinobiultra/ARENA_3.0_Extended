"""W41 and W42: the exercises' checks, the maps, the network, and every number in the guide."""

import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import core, w41, w42
from .loops import Network, deal, one_block_per_pass, places, train, walk

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def guide(week: str) -> str:
    """One week's section, without the toy study below it."""
    section = next(part for part in re.split(r"(?m)^## ", README) if part.startswith(week))
    return section.split("### Bonus")[0]


def before_the_prediction(week: str) -> str:
    return guide(week).split("```bash")[0]


def named(name, function):
    function.__name__ = name
    return function


# The cards and the network


def test_every_arrow_leads_to_the_end():
    cards = deal(20, 4, 16, torch.Generator().manual_seed(0))
    path = walk(cards, 20)
    assert (path[..., 0] == cards.name).all() and (path[..., 1] == cards.points_to).all()
    assert (path.gather(2, cards.steps[..., None])[..., 0] == cards.end).all()
    earlier = path.gather(2, (cards.steps - 1).clamp(min=0)[..., None])[..., 0]
    assert ((earlier == cards.end) == (cards.steps == 0)).all()
    assert (path[..., -1] == cards.end).all()
    ends = cards.name == cards.points_to
    assert (ends.sum(1) == 4).all() and (ends == (cards.steps == 0)).all()
    found = cards.name.gather(1, places(cards).gather(1, cards.name))
    assert (found == cards.name).all()


def test_the_order_of_the_cards_gives_nothing_away():
    """Shuffle a map's cards, and the network's answers move along with them."""
    cards = deal(3, 4, 8, torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    network, order = Network(), torch.randperm(32)
    start = network.start(cards)
    states = w41.think(network.blocks[0], start, 3)
    shuffled = w41.think(network.blocks[0], start[:, order], 3)
    assert_close(shuffled[-1], states[-1][:, order], atol=1e-4, rtol=1e-4)


def test_attention_is_what_the_block_uses():
    torch.manual_seed(0)
    block, state = Network().blocks[0], torch.randn(2, 5, 64)
    looks = block.attention(state)
    assert_close(looks.sum(-1), torch.ones(2, 2, 5))
    value = block.split(block.norm_1(state), block.value)[0]
    mixed = state + block.out((looks @ value).transpose(1, 2).flatten(2))
    assert_close(block(state), mixed + block.mlp(block.norm_2(mixed)), atol=1e-5, rtol=1e-4)


def test_training_learns_and_is_repeatable():
    cards = deal(64, 1, 4, torch.Generator().manual_seed(5))

    def share(steps):
        network = train(w41.think, trails=1, length=4, passes=[1], steps=steps, seed=3)
        state = w41.think(network.blocks[0], network.start(cards), 1)[-1]
        return (network.read(state).argmax(-1) == cards.end).float().mean().item()

    assert share(20) == share(20)
    assert share(400) > 0.5 > share(1)


def test_untied_passes_start_over_with_the_first_block():
    blocks = [lambda x, k=k: x + 10**k for k in range(3)]
    states = one_block_per_pass(blocks)(None, torch.zeros(1), 5)
    assert [int(state) for state in states] == [0, 1, 11, 111, 112, 122]


# The exercises


@pytest.mark.parametrize("function", [w41.think, w41.by_steps, w42.fit_reader, w42.steps_ahead])
def test_checks_accept_the_solutions(function):
    (w41 if function.__module__.endswith("w41") else w42).check(function)


def steps_ahead_one_by_one(said, path):
    answer = torch.full_like(said, -1)
    for m in range(said.shape[0]):
        for c in range(said.shape[1]):
            for k in reversed(range(path.shape[2])):
                if path[m, c, k] == said[m, c]:
                    answer[m, c] = k
    return answer


def by_steps_with_counts(said, end, steps):
    right, count = torch.zeros(int(steps.max()) + 1), torch.zeros(int(steps.max()) + 1)
    right.index_add_(0, steps.flatten(), (said == end).flatten().float())
    count.index_add_(0, steps.flatten(), torch.ones(steps.numel()))
    return right / count


def reader_in_double_precision(states, labels, strength=0.01):
    x, y = states.double(), torch.eye(64, dtype=torch.double)[labels]
    weights = torch.linalg.pinv(x.T @ x + strength * len(x) * torch.eye(x.shape[1])) @ x.T @ y
    return lambda new: (new.double() @ weights).argmax(-1)


def test_checks_accept_other_right_answers():
    w42.check(named("steps_ahead", steps_ahead_one_by_one))
    w41.check(named("by_steps", by_steps_with_counts))
    w42.check(named("fit_reader", reader_in_double_precision))


def loop_that_forgets_the_start(block, start, passes, reset=False):
    return w41.think(block, start, passes, reset)[1:]


def loop_that_always_forgets(block, start, passes, reset=False):
    return w41.think(block, start, passes, reset=True)


def loop_without_a_reset(block, start, passes, reset=False):
    return w41.think(block, start, passes)


def nearer_cards_too(said, end, steps):
    return [(said == end)[steps <= k].float().mean().item() for k in range(int(steps.max()) + 1)]


def share_of_all_cards(said, end, steps):
    right = said == end
    return [(right & (steps == k)).float().mean().item() for k in range(int(steps.max()) + 1)]


def scores_instead_of_names(states, labels, strength=0.01):
    targets = torch.eye(64)[labels]
    penalty = strength * len(states) * torch.eye(states.shape[1])
    weights = torch.linalg.solve(states.T @ states + penalty, states.T @ targets)
    return lambda new: new @ weights


def zero_when_missing(said, path):
    return (path == said[..., None]).int().argmax(-1)


def the_last_match(said, path):
    match = (path == said[..., None]).flip(-1)
    last = path.shape[-1] - 1 - match.int().argmax(-1)
    return torch.where(match.any(-1), last, -1)


@pytest.mark.parametrize(
    ("week", "name", "mistake", "message"),
    [
        (w41, "think", loop_that_forgets_the_start, "Put the start"),
        (w41, "think", loop_that_always_forgets, "go on from the state"),
        (w41, "think", loop_without_a_reset, "With `reset`"),
        (w41, "by_steps", nearer_cards_too, "not the nearer ones"),
        (w41, "by_steps", share_of_all_cards, "number of cards at that distance"),
        (w42, "fit_reader", scores_instead_of_names, "one name per state"),
        (w42, "steps_ahead", zero_when_missing, "Return -1"),
        (w42, "steps_ahead", the_last_match, "take the nearest"),
    ],
)
def test_checks_name_the_mistake(week, name, mistake, message):
    with pytest.raises(AssertionError, match=message):
        week.check(named(name, mistake))
