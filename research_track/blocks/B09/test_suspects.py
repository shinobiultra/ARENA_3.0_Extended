"""W43: the stories, the Bayes classifier, the network's memory and the exercises' checks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import w43
from .suspects import (
    ALIBI,
    FIRST,
    MIDDLE,
    NOT,
    PAGE,
    SECOND,
    Reader,
    bayes,
    close_cases,
    draw,
    page_number,
    sight,
    train_reader,
)


def seeded(seed=0):
    return torch.Generator().manual_seed(seed)


def small_network():
    torch.manual_seed(0)
    return Reader().requires_grad_(False)


def named(name, function):
    function.__name__ = name
    return function


# The stories


def test_the_alibi_never_clears_the_culprit():
    story, guilty = draw(2000, seeded())
    assert (story[:, ALIBI] - NOT != guilty).all()
    votes = torch.stack([(story[:, PAGE] == k).sum(1) for k in range(3)], 1)
    share = votes.gather(1, guilty[:, None]).sum() / votes.sum()
    assert abs(share - 0.6) < 0.02


def test_bayes_agrees_with_counting_stories():
    """Among many random stories with the same votes, the culprit is as frequent as Bayes says."""
    story, guilty = draw(400_000, seeded(1))
    votes = torch.stack([(story[:, PAGE] == k).sum(1) for k in range(3)], 1)
    same = (votes == torch.tensor([2, 1, 1])).all(1)
    first = bayes(story[same])[0].mean(0)
    counted = torch.bincount(guilty[same], minlength=3) / same.sum()
    assert same.sum() > 2000
    assert_close(first, counted, atol=0.03, rtol=0)
    cleared = same & (story[:, ALIBI] == NOT)
    second = bayes(story[cleared])[1].mean(0)
    counted = torch.bincount(guilty[cleared], minlength=3) / cleared.sum()
    assert_close(second, counted, atol=0.04, rtol=0)


def test_a_story_and_its_twin_differ_only_in_who_comes_second():
    cases = close_cases(500, w43.VOTES, seeded(2))
    story, leader = cases["story"], cases["leader"]
    twin = w43.make_twin(story, leader)
    own, other = bayes(story), bayes(twin)
    assert (own[0].argmax(1) == leader).all() and (other[0].argmax(1) == leader).all()
    assert_close(own[0].amax(1), other[0].amax(1))
    assert (own[0].argsort(1)[:, 1] == cases["second"]).all()
    assert (own[1].argmax(1) == cases["second"]).all()
    assert (other[1].argmax(1) == cases["third"]).all()
    partner = w43.other_order(story)
    assert not torch.equal(partner, story)
    assert_close(bayes(partner)[1], own[1])


def test_the_main_swaps_are_held_out_but_one_witness_fewer_can_overlap():
    cases = w43.test_stories()
    story, leader = cases["story"], cases["leader"]
    assert len(page_number(story).unique()) == 1000
    for tested in (story, w43.make_twin(story, leader), w43.other_order(story)):
        assert not w43.eligible_for_training(tested).any()

    fewer = w43.one_witness_fewer(story, cases["second"])
    reserved = set(page_number(w43.random_stories()[0]).tolist())
    # These pages have counts (3, 1, 1), so only the random stories can have reserved them.
    expected = torch.tensor([number not in reserved for number in page_number(fewer).tolist()])
    assert expected.sum().item() == 972
    assert_close(w43.eligible_for_training(fewer), expected)
    fewer[:, ALIBI] = NOT + (fewer[:, ALIBI] - NOT + 1) % 3
    assert_close(w43.eligible_for_training(fewer), expected)


def test_training_respects_the_reserved_pages(monkeypatch):
    pages = w43.keep_out()
    shown, run = [], Reader.run

    def watched(self, story, *rest):
        shown.append(page_number(story))
        return run(self, story, *rest)

    monkeypatch.setattr(Reader, "run", watched)
    network = train_reader(0.5, steps=20, keep_out=pages)
    assert [len(batch) for batch in shown] == [256] * 20
    assert not torch.isin(torch.cat(shown), pages).any()
    assert 0 < network.vanished < 20


# The network


def test_no_position_looks_ahead_or_at_a_hidden_page():
    network, (story, _) = small_network(), draw(6, seeded(3))
    scores = network.run(story, sight(True))[0]
    changed = story.clone()
    changed[:, ALIBI] = NOT + (story[:, ALIBI] - NOT + 1) % 3
    assert_close(network.run(changed, sight(True))[0][:, :ALIBI], scores[:, :ALIBI])
    # With the page gone, the witnesses still reach the end through the first answer. Without
    # that road as well, nothing about them is left.
    hidden = sight(False)
    hidden[ALIBI:, MIDDLE] = False
    other = story.clone()
    other[:, PAGE] = story.flip(0)[:, PAGE]
    assert_close(network.run(other, hidden)[0][:, SECOND], network.run(story, hidden)[0][:, SECOND])


def test_swapping_nothing_or_everything():
    network, allowed = small_network(), sight(True)
    cases = close_cases(8, w43.VOTES, seeded(4))
    story, twin = cases["story"], w43.make_twin(cases["story"], cases["leader"])
    scores, own = network.run(story, allowed)
    twin_scores, theirs = network.run(twin, allowed)
    places = PAGE + MIDDLE
    nothing = network.run(story, allowed, w43.swap(own, theirs, []), places)[0]
    assert_close(nothing[:, SECOND], scores[:, SECOND])
    everything = network.run(story, allowed, w43.swap(own, theirs, places), places)[0]
    assert_close(everything[:, SECOND], twin_scores[:, SECOND])
    assert_close(everything[:, FIRST], twin_scores[:, FIRST])


# The exercises


@pytest.mark.parametrize("function", [w43.make_twin, w43.swap])
def test_checks_accept_the_solutions(function):
    w43.check(function)


def twin_word_by_word(story, leader):
    rows = []
    for row, first in zip(story.tolist(), leader.tolist(), strict=True):
        a, b = (k for k in range(3) if k != first)
        rows.append([{a: b, b: a}.get(word, word) for word in row])
    return torch.tensor(rows)


def swap_with_a_mask(own, twin, positions):
    chosen = torch.zeros(own[0].shape[1], dtype=torch.bool)
    chosen[list(positions)] = True
    return [torch.where(chosen[:, None], b, a) for a, b in zip(own, twin, strict=True)]


def test_checks_accept_other_right_answers():
    w43.check(named("make_twin", twin_word_by_word))
    w43.check(named("make_twin", lambda story, leader: twin_word_by_word(story, leader).int()))
    w43.check(named("swap", swap_with_a_mask))


def twin_of_one_rival(story, leader):
    second = (leader + 1) % 3
    return torch.where(story == second[:, None], (leader[:, None] + 2) % 3, story)


def twin_with_the_leader_too(story, leader):
    return torch.where(story < 3, 2 - story, story)


def twin_with_the_next_two(story, leader):
    """Thinks that the two rivals always have neighbouring numbers."""
    low = torch.where(leader == 0, 1, 0)[:, None]
    return torch.where((story == low) | (story == low + 1), 2 * low + 1 - story, story)


def twin_that_counts(story, leader):
    seen = torch.stack([(story == suspect).sum(1) for suspect in range(3)], 1)
    return w43.make_twin(story, seen.argmax(1))


def twin_with_float_tokens(story, leader):
    return w43.make_twin(story, leader).float()


def swap_two_blocks_only(own, twin, positions):
    return w43.swap(own[:2], twin[:2], positions)


def swap_with_one_story(own, twin, positions):
    return w43.swap(own, [block[:1].expand_as(block) for block in twin], positions)


def swap_with_average_change(own, twin, positions):
    pooled = [a + (b - a).mean(dim=0) for a, b in zip(own, twin, strict=True)]
    return w43.swap(own, pooled, positions)


def swap_reusing_block_zero_change(own, twin, positions):
    change = twin[0] - own[0]
    return w43.swap(own, [layer + change for layer in own], positions)


def swap_that_mutates_own_on_empty_positions(own, twin, positions):
    if not positions:
        own[0].zero_()
    return w43.swap(own, twin, positions)


def swap_in_place(own, twin, positions):
    for mine, theirs in zip(own, twin, strict=True):
        mine[:, positions] = theirs[:, positions]
    return own


def swap_that_spoils_the_twin(own, twin, positions):
    mixture = w43.swap(own, twin, positions)
    for mine, theirs in zip(own, twin, strict=True):
        theirs.copy_(mine)
    return mixture


def swap_first_block_only(own, twin, positions):
    return [*swap_with_a_mask(own[:1], twin[:1], positions), *own[1:]]


def swap_everything_else(own, twin, positions):
    return swap_with_a_mask(twin, own, positions)


@pytest.mark.parametrize(
    ("name", "mistake", "message"),
    [
        ("make_twin", twin_of_one_rival, "in both directions"),
        ("make_twin", twin_with_the_leader_too, "who saw the leader"),
        ("make_twin", twin_with_the_next_two, "who saw the leader|the other two are 0 and 2"),
        ("make_twin", twin_that_counts, "who saw the leader|the other two are 0 and 2"),
        ("make_twin", twin_with_float_tokens, "embedding needs token IDs"),
        ("swap", swap_two_blocks_only, "one tensor per block"),
        ("swap", swap_with_one_story, "from the twin in block 0"),
        ("swap", swap_with_average_change, "from the twin in block 0"),
        ("swap", swap_reusing_block_zero_change, "from the twin in block 1"),
        ("swap", swap_that_mutates_own_on_empty_positions, "Copy each tensor"),
        ("swap", swap_in_place, "Copy each tensor"),
        ("swap", swap_that_spoils_the_twin, "changed `twin`"),
        ("swap", swap_first_block_only, "from the twin in block 1"),
        ("swap", swap_everything_else, "from the twin in block 0"),
    ],
)
def test_checks_name_the_mistake(name, mistake, message):
    with pytest.raises(AssertionError, match=message):
        w43.check(named(name, mistake))


def test_the_planted_mistake_moves_one_witness_too():
    names = dict(vars(w43))
    exec(w43.BROKEN, names)  # noqa: S102
    own, twin = [torch.zeros(1, 14, 2)], [torch.ones(1, 14, 2)]
    moved = names["broken_swap"](own, twin, MIDDLE)[0][0, :, 0].nonzero()[:, 0].tolist()
    assert moved == [PAGE[-1], *MIDDLE]
    assert names["broken_swap"](own, twin, [])[0].sum() == 0
