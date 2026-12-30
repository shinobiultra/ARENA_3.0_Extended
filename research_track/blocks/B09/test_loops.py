"""W41 and W42: the maps, the network, the helpers, and the exercises' checks."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import w41, w42
from .loops import Network, deal, one_block_per_pass, places, train, walk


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


# The helpers


def test_the_score_by_distance():
    said = torch.tensor([[7, 7, 7, 1, 1, 3], [2, 2, 5, 9, 9, 9]])
    end = torch.tensor([[7, 7, 7, 7, 7, 7], [2, 2, 2, 9, 9, 9]])
    steps = torch.tensor([[0, 0, 1, 3, 3, 3], [0, 1, 1, 0, 2, 3]])
    assert w41.by_steps(said, end, steps) == pytest.approx([1, 2 / 3, 1, 1 / 4])


def test_steps_ahead_counts_from_the_card_and_takes_the_nearest():
    path = torch.tensor(
        [
            [[5, 9, 2, 7], [9, 2, 7, 7], [2, 7, 7, 7]],
            [[1, 2, 3, 4], [2, 3, 4, 4], [3, 4, 4, 4]],
        ]
    )
    said = torch.tensor([[5, 7, 1], [4, 2, 9]])
    assert w42.steps_ahead(said, path).tolist() == [[0, 2, -1], [3, 0, -1]]


def test_one_changed_card_and_the_cards_behind_it():
    """A perfect loop: every pass copies the arrow of the card that a card points to."""
    cards = deal(6, 4, 16, torch.Generator().manual_seed(0))
    path, maps = walk(cards, 16), torch.arange(6)
    card = (cards.steps == 1).int().argmax(1)
    arrows = cards.points_to.clone()
    arrows[maps, card] = cards.name[
        maps, ((cards.steps == 11) & (cards.end != cards.end[maps, card][:, None])).int().argmax(1)
    ]
    place = places(cards)

    def block(state):
        return state.gather(1, place.gather(1, state[..., 0])[..., None])

    first, twin = (block(x[..., None]) for x in (cards.points_to, arrows))
    assert (first[..., 0] == path[..., 2]).all()
    tables = w41.who_notices(block, lambda state: state[..., 0], first, twin, card, 3)
    behind = torch.where(cards.end == cards.end[maps, card][:, None], cards.steps - 1, -1)
    for table, expected in zip(tables, (1, 2, 4, 8), strict=True):
        assert (table.sum(1) == expected).all()
        assert sorted(set(behind[table].tolist())) == list(range(0, 2 * expected, 2))


def test_stale_cards_restores_four_sources_together(monkeypatch):
    """Use a pass counter in place of the network so we can see which cards get reset."""
    cards = w41.test_cards(maps=3)
    calls = []

    def block(state):
        calls.append(state[..., 0].clone())
        return state + 1

    counter = SimpleNamespace(
        blocks=[block], start=lambda x: torch.zeros_like(x.steps)[..., None], read=lambda x: x
    )
    monkeypatch.setattr(w41, "test_cards", lambda: cards)
    monkeypatch.setattr(w41, "trained", lambda *_: counter)
    w41.stale_cards(seeds=[0])

    # Three ordinary passes, one restoring all arrivals, then one per target distance.
    for steps, state in zip(w41.FAR, calls[4:], strict=True):
        sources = cards.steps == steps - 8
        assert (sources.sum(1) == 4).all()
        arrival = 1 if steps <= 10 else 2 if steps <= 12 else 3
        assert torch.equal(state, torch.where(sources, arrival, 3))


# The exercises


@pytest.mark.parametrize("function", [w41.think, w41.who_notices, w42.fit_reader, w42.one_reader])
def test_checks_accept_the_solutions(function):
    (w41 if function.__module__.endswith("w41") else w42).check(function)


def step_by_step(block, read, state, twin, card, passes):
    changed = torch.stack([row.clone() for row in state])
    for row, place in enumerate(card.tolist()):
        changed[row, place] = twin[row, place]
    tables = [read(changed) != read(state)]
    for _ in range(passes):
        state, changed = block(state), block(changed)
        tables.append(read(changed) != read(state))
    return tables


def reader_in_double_precision(states, labels, strength=0.01):
    x, y = states.double(), torch.eye(64, dtype=torch.double)[labels]
    weights = torch.linalg.pinv(x.T @ x + strength * len(x) * torch.eye(x.shape[1])) @ x.T @ y
    return lambda new: (new.double() @ weights).argmax(-1)


def test_checks_accept_other_right_answers():
    w41.check(named("who_notices", step_by_step))
    w42.check(named("fit_reader", reader_in_double_precision))


def loop_that_forgets_the_start(block, start, passes, reset=False):
    return w41.think(block, start, passes, reset)[1:]


def loop_that_always_forgets(block, start, passes, reset=False):
    return w41.think(block, start, passes, reset=True)


def loop_without_a_reset(block, start, passes, reset=False):
    return w41.think(block, start, passes)


def loop_that_resets_once(block, start, passes, reset=False):
    return [start] + [block(start)] * passes if reset else w41.think(block, start, passes)


def loop_without_a_gradient(block, start, passes, reset=False):
    return [state.detach() for state in w41.think(block, start, passes, reset)]


def change_in_place(block, read, state, twin, card, passes):
    before = [read(x) for x in w41.think(block, state, passes)]
    state[torch.arange(len(state)), card] = twin[torch.arange(len(state)), card]
    after = [read(x) for x in w41.think(block, state, passes)]
    return [old != new for old, new in zip(before, after, strict=True)]


def the_same_card_in_every_map(block, read, state, twin, card, passes):
    changed = state.clone()
    changed[:, card] = twin[:, card]
    runs = w41.think(block, state, passes), w41.think(block, changed, passes)
    return [read(old) != read(new) for old, new in zip(*runs, strict=True)]


def compared_with_the_first_states(block, read, state, twin, card, passes):
    changed = state.clone()
    maps = torch.arange(len(state))
    changed[maps, card] = twin[maps, card]
    return [read(state) != read(new) for new in w41.think(block, changed, passes)]


def only_after_the_passes(block, read, state, twin, card, passes):
    return w41.who_notices(block, read, state, twin, card, passes)[1:]


def only_the_count(block, read, state, twin, card, passes):
    return [table.sum(1) for table in w41.who_notices(block, read, state, twin, card, passes)]


def compared_by_state(block, read, state, twin, card, passes):
    return w41.who_notices(block, lambda x: x.sum(-1), state, twin, card, passes)


def only_one_feature(block, read, state, twin, card, passes):
    partial = state.clone()
    partial[..., 0] = twin[..., 0]
    return w41.who_notices(block, read, state, partial, card, passes)


def ignore_the_readout(block, read, state, twin, card, passes):
    return w41.who_notices(block, lambda x: x[..., 0], state, twin, card, passes)


def put_back_after_every_pass(block, read, state, twin, card, passes):
    maps, changed, tables = torch.arange(len(state)), state, []
    for step in range(passes + 1):
        if step:
            state, changed = block(state), block(changed)
        changed = changed.clone()
        changed[maps, card] = twin[maps, card]
        tables.append(read(changed) != read(state))
    return tables


def scores_instead_of_names(states, labels, strength=0.01):
    targets = torch.eye(64)[labels]
    penalty = strength * len(states) * torch.eye(states.shape[1])
    weights = torch.linalg.solve(states.T @ states + penalty, states.T @ targets)
    return lambda new: new @ weights


def penalty_for_one_card(states, labels, strength=0.01):
    return w42.fit_reader(states, labels, strength / len(states))


def penalty_on_every_entry(states, labels, strength=0.01):
    targets = torch.eye(64)[labels]
    weights = torch.linalg.solve(states.T @ states + strength * len(states), states.T @ targets)
    return lambda new: (new @ weights).argmax(-1)


def zero_when_missing(before, labels, after, path):
    return [row.clamp(min=0) for row in w42.one_reader(before, labels, after, path)]


def last_match(before, labels, after, path):
    reader = w42.fit_reader(before[2], labels)
    steps = torch.arange(path.shape[-1])
    return [torch.where(path == reader(state)[:, None], steps, -1).amax(-1) for state in after]


def fitted_after_every_pass(before, labels, after, path):
    readers = [w42.fit_reader(states, labels) for states in before]
    return [w42.steps_ahead(read(x), path) for read, x in zip(readers, after, strict=True)]


def only_the_other_passes(before, labels, after, path):
    return w42.one_reader(before, labels, [after[1], after[3]], path)


def names_instead_of_steps(before, labels, after, path):
    reader = w42.fit_reader(before[2], labels)
    return [reader(state) for state in after]


def fitted_too_early(before, labels, after, path):
    return w42.one_reader([before[1]] * 4, labels, after, path)


def fitted_on_all_passes(before, labels, after, path):
    states, names = torch.cat(before), labels.repeat(len(before))
    return w42.one_reader([states] * 4, names, after, path)


def fitted_on_the_new_cards(before, labels, after, path):
    return w42.one_reader(after, path[:, 4], after, path)


def one_number_for_all_cards(before, labels, after, path):
    rows = w42.one_reader(before, labels, after, path)
    return [torch.full_like(row, int(row.mode().values)) for row in rows]


@pytest.mark.parametrize(
    ("week", "name", "mistake", "message"),
    [
        (w41, "think", loop_that_forgets_the_start, "Put the start"),
        (w41, "think", loop_that_always_forgets, "go on from the state"),
        (w41, "think", loop_without_a_reset, "With `reset`"),
        (w41, "think", loop_that_resets_once, "the same work"),
        (w41, "think", loop_without_a_gradient, "needs the gradient"),
        (w41, "who_notices", change_in_place, "Work on a copy"),
        (w41, "who_notices", the_same_card_in_every_map, "Change one card in each map"),
        (w41, "who_notices", compared_with_the_first_states, "same number of passes"),
        (w41, "who_notices", only_after_the_passes, "right after the change"),
        (w41, "who_notices", only_the_count, r"\[map, card\]"),
        (w41, "who_notices", compared_by_state, "names that `read` gives"),
        (w41, "who_notices", only_one_feature, "whole state"),
        (w41, "who_notices", ignore_the_readout, "second coordinate"),
        (w41, "who_notices", put_back_after_every_pass, "once, at the start"),
        (w42, "fit_reader", scores_instead_of_names, "one name per state"),
        (w42, "fit_reader", penalty_for_one_card, "grow with the number of cards"),
        (w42, "fit_reader", penalty_on_every_entry, "diagonal"),
        (w42, "one_reader", zero_when_missing, "-1"),
        (w42, "one_reader", last_match, "first step"),
        (w42, "one_reader", fitted_after_every_pass, "Fit the reader once"),
        (w42, "one_reader", only_the_other_passes, "one tensor for every pass"),
        (w42, "one_reader", names_instead_of_steps, "not its name"),
        (w42, "one_reader", fitted_too_early, "after pass 2"),
        (w42, "one_reader", fitted_on_all_passes, "after pass 2"),
        (w42, "one_reader", fitted_on_the_new_cards, r"on `before\[2\]`"),
        (w42, "one_reader", one_number_for_all_cards, "its own number"),
    ],
)
def test_checks_name_the_mistake(week, name, mistake, message):
    with pytest.raises(AssertionError, match=message):
        week.check(named(name, mistake))


def test_your_loop_is_trained_again_only_when_you_change_it(monkeypatch):
    calls = []

    def train(function, **options):
        calls.append(function)
        return len(calls)

    def mine(block, start, passes, reset=False):
        return w41.think(block, start, passes, reset)

    monkeypatch.setattr(w41, "TRAINED", {})
    monkeypatch.setattr(w41, "train", train)
    assert [w41.trained(own=mine) for _ in range(2)] == [1, 1]
    assert w41.trained() == 1  # W42 looks inside the loop that you trained
    assert w41.trained(own=w41.think) == 2 and calls == [mine, w41.think]
    assert w41.trained("three blocks") == 3
