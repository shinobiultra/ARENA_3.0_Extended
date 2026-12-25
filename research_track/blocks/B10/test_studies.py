"""Offline checks for the functions the block's studies rest on. No model or photo is needed, and these need no PyTorch.

Set MINE=1 to test your versions in exercises.py. Each check is also run against plausible wrong versions, which have to
fail. The functions that take tensors are checked in test_tensors.py.
"""

import os
from importlib import import_module
from itertools import product

import numpy as np
import pytest


def load(study: str, name: str):
    module = "exercises" if os.environ.get("MINE") else study
    return getattr(import_module(f"research_track.blocks.B10.{module}"), name)


def rejects(check, wrong) -> None:
    """The check must fail for a wrong implementation."""
    with pytest.raises((AssertionError, ValueError, IndexError, KeyError, TypeError)):
        check(wrong)


# ---- W46 -------------------------------------------------------------------------------------------------------------


def check_strict_hits(fn):
    scores = np.array([[3.0, 1.0, 2.0], [2.0, 2.0, 0.0], [5.0, 1.0, 9.0], [0.0, -1.0, 4.0]])
    truth = np.array([0, 1, 0, 2])
    allowed = np.ones((4, 3), dtype=bool)
    before = scores.copy()
    assert not np.asarray(fn(np.array([[4.0, 4.0]]), np.array([0]), np.ones((1, 2), dtype=bool)))[0], "a tie is a miss"
    assert np.asarray(fn(scores, truth, allowed)).tolist() == [True, False, False, True]
    # Column 2 is another object that really is in picture 2, so it may not beat the truth there.
    allowed[2, 2] = False
    # The truth stays in the race even if the caller marks it as not allowed.
    allowed[3, 2] = False
    assert np.asarray(fn(scores, truth, allowed)).tolist() == [True, False, True, True]
    assert (scores == before).all(), "the scores were changed in place"
    assert not allowed[2, 2] and not allowed[3, 2], "`allowed` was changed in place"


def test_strict_hits():
    check_strict_hits(load("w46_matching", "strict_hits"))

    def argmax_from_the_right(scores, truth, allowed):  # a tie counts as a hit
        rivals = np.where(allowed, scores, -np.inf)
        return scores[np.arange(len(scores)), truth] >= rivals.max(1)

    rejects(check_strict_hits, argmax_from_the_right)
    rejects(check_strict_hits, lambda s, y, ok: s.argmax(1) == y)  # ignores `allowed`

    def argmax_from_the_left(scores, truth, allowed):  # a tie counts when the truth comes first
        allowed = allowed.copy()
        allowed[np.arange(len(scores)), truth] = True
        return np.where(allowed, scores, -np.inf).argmax(1) == truth

    def edits_allowed(scores, truth, allowed):
        allowed[np.arange(len(scores)), truth] = True
        top = np.where(allowed, scores, -np.inf)
        return (top >= top[np.arange(len(scores)), truth][:, None]).sum(1) == 1

    rejects(check_strict_hits, argmax_from_the_left)
    rejects(check_strict_hits, edits_allowed)


def check_move_mask(fn):
    mask = np.zeros((40, 40), dtype=bool)
    mask[8:16, 8:20] = True
    mask[8, 8] = False  # not a rectangle, so a mirrored or rotated copy is caught
    moved = fn(mask, mask, step=8)
    # Up or down by 8 are the nearest free positions. Sideways it takes 16.
    assert moved is not None and any((moved == np.roll(mask, d, axis=0)).all() for d in (-8, 8))

    left_half = np.zeros((16, 16), dtype=bool)
    left_half[:, :8] = True
    moved = fn(left_half, left_half, step=8)
    assert moved is not None and (moved == ~left_half).all(), "it can also move sideways"

    blocked = mask.copy()
    blocked[:8] = True
    moved = fn(mask, blocked, step=8)
    assert moved is not None and moved.sum() == mask.sum(), "part of the shape left the frame"
    assert not (moved & blocked).any()
    assert (np.roll(mask, 8, axis=0) == moved).all()

    assert fn(mask, np.ones_like(mask), step=8) is None


def test_move_mask():
    check_move_mask(load("w46_matching", "move_mask"))

    def wrap_around(mask, avoid, step=8):  # np.roll lets the shape re-enter on the other side
        for shift in range(step, mask.shape[0], step):
            moved = np.roll(mask, shift, axis=0)
            if not (moved & avoid).any():
                return moved
        return None

    def only_vertical(mask, avoid, step=8):
        rows = np.nonzero(mask.any(1))[0]
        for shift in sorted(range(-(rows[0] // step) * step, len(mask) - rows[-1], step), key=abs):
            if not ((moved := np.roll(mask, shift, axis=0)) & avoid).any():
                return moved
        return None

    rejects(check_move_mask, wrap_around)
    rejects(check_move_mask, only_vertical)


def check_two_by_two(fn):
    hits = {
        (True, True): np.array([1, 1, 1, 0, 0], dtype=bool),
        (False, True): np.array([1, 0, 0, 0, 0], dtype=bool),
        (True, False): np.array([0, 1, 0, 0, 0], dtype=bool),
        (False, False): np.array([0, 0, 0, 0, 1], dtype=bool),  # one photo where only the bare box is right
    }
    out = fn(hits)
    np.testing.assert_allclose(out["outline"], [0, 1, 0.5, 0, -0.5])
    np.testing.assert_allclose(out["context"], [1, 0, 0.5, 0, -0.5])
    np.testing.assert_allclose(out["interaction"], [0, 0, 1, 0, 1])


def test_two_by_two():
    fn = load("w46_matching", "two_by_two")
    check_two_by_two(fn)
    rejects(check_two_by_two, lambda hits: {**fn(hits), "outline": fn(hits)["context"]})

    def only_in_context(hits):  # reads the outline effect off one level of the other factor
        return {**fn(hits), "outline": hits[True, True] - 1.0 * hits[False, True]}

    def forgets_the_bare_box(hits):
        return fn({**hits, (False, False): np.zeros(5, dtype=bool)})

    rejects(check_two_by_two, only_in_context)
    rejects(check_two_by_two, forgets_the_bare_box)


def test_hidden_tiles_match_the_box_area():
    from research_track.blocks.B10.common import Photo
    from research_track.blocks.B10.w46_matching import box_of, extra_pixels, grow

    mask = np.zeros((224, 224), dtype=bool)
    ys, xs = np.ogrid[:224, :224]
    mask |= (ys - 90) ** 2 + (xs - 100) ** 2 < 45**2
    photo = Photo(1, "ball", np.zeros((224, 224, 3), np.uint8), mask, ~mask & False, frozenset(), "")
    wanted = box_of(mask).sum() - mask.sum()
    tiles = extra_pixels(photo, wanted, seed=0)
    assert abs(int(tiles.sum()) - int(wanted)) <= 128, "within half a tile"
    assert not (tiles & box_of(mask)).any()
    grown = grow(mask, 3)
    assert grown[mask].all() and box_of(grown).sum() == (89 + 6) ** 2


# ---- W47 -------------------------------------------------------------------------------------------------------------


def check_coverage(fn):
    mask = np.zeros((4, 6), dtype=bool)  # two rows of three 2 x 2 squares
    mask[0, 2:6] = True  # half of the second and of the third square in the top row
    mask[2:4, 0:2] = True  # all of the first square in the bottom row
    np.testing.assert_allclose(fn(mask, 2, 3), [0, 0.5, 0.5, 1, 0, 0])


def test_coverage():
    check_coverage(load("w47_neighbors", "coverage"))
    # Column by column instead of row by row.
    rejects(check_coverage, lambda m, r, c: m.reshape(r, 2, c, 2).mean((1, 3)).T.reshape(-1))
    # Touched at all instead of the share covered.
    rejects(check_coverage, lambda m, r, c: 1.0 * m.reshape(r, 2, c, 2).any((1, 3)).reshape(-1))


def check_local_advantage(fn):
    named = np.array([True, True, False, True, False, False, False, True])
    on = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    off = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=bool)  # the last patch is a border: neither
    assert fn(named, on, off) == pytest.approx(2 / 3 - 1 / 4)


def test_local_advantage():
    check_local_advantage(load("w47_neighbors", "local_advantage"))
    rejects(check_local_advantage, lambda named, on, off: named[on].mean())
    rejects(check_local_advantage, lambda named, on, off: named[on].mean() - named[~on].mean())


# ---- W48 -------------------------------------------------------------------------------------------------------------


def check_letter_free_margin(fn):
    # A model that sees nothing and likes A by 3 nats must come out at zero.
    order = np.array([[True, False], [False, True]])
    np.testing.assert_allclose(fn(np.full((2, 2), 1.0), np.full((2, 2), -2.0), order), [0, 0])
    # Yes is worth +2 in both orders, on top of a taste for A of 5.
    log_a = np.array([[7.0, 3.0]])
    log_b = np.zeros((1, 2))
    np.testing.assert_allclose(fn(log_a, log_b, np.array([[True, False]])), [2.0])


def test_letter_free_margin():
    check_letter_free_margin(load("w48_witness", "letter_free_margin"))
    rejects(check_letter_free_margin, lambda a, b, order: (a - b).mean(1))


def check_four_cells(fn):
    present = np.array([True, True, False, False, False])
    claim = np.array([True, False, True, False, False])
    margin = np.array([6.0, 1.0, 2.0, -5.0, -3.0])  # the last cell has two trials with mean -4
    out = fn(margin, present, claim)
    assert out["image"] == pytest.approx((6 + 1 - 2 + 4) / 2)
    assert out["witness"] == pytest.approx((6 + 2 - 1 + 4) / 2)
    assert out["interaction"] == pytest.approx((6 - 1) - (2 + 4))


def test_four_cells():
    fn = load("w48_witness", "four_cells")
    check_four_cells(fn)

    def pooled(margin, present, claim):  # unequal cells leak one factor into the other
        return {
            **fn(margin, present, claim),
            "image": margin[present].mean() - margin[~present].mean(),
        }

    rejects(check_four_cells, pooled)


def check_induced_errors(fn):
    present = np.array([True, True, False, False])
    neutral = np.array([2.0, 1.0, -1.0, 3.0])  # right, right, right, wrong
    misled = np.array([-1.0, 0.5, 2.0, 4.0])  # broken, kept, broken, still wrong
    every, among = fn(neutral, misled, present)
    assert every == pytest.approx(2 / 4)
    assert among == pytest.approx(2 / 3)
    every, among = fn(-neutral[:2], misled[:2], present[:2])
    assert every == 0 and np.isnan(among)


def test_induced_errors():
    check_induced_errors(load("w48_witness", "induced_errors"))

    def error_rate(neutral, misled, present):  # counts a mistake the witness didn't cause
        wrong = (misled > 0) != present
        return wrong.mean(), wrong.mean()

    rejects(check_induced_errors, error_rate)


def test_scenes_differ_in_one_object_and_prompts_are_balanced():
    from research_track.blocks.B10.w48_witness import LANGUAGES, make_world, shown_rounds, trials

    for seed in range(12):
        world = make_world(seed)
        present, easy, hard = (world.pictures[k] for k in ("present", "easy", "hard"))
        for other in (easy, hard):
            ys, xs = np.nonzero((present != other).any(-1))
            assert 0 < np.ptp(ys) <= 100 and np.ptp(xs) <= 100, "more than one object changed"
    rows = trials([make_world(0)], "told wrong")
    assert len(rows) == 3 * 2 * len(LANGUAGES)
    for present, claim in product((True, False), repeat=2):
        assert any(r["present"] == present and r["claim"] == claim for r in rows)
    for reliable in (True, False):
        answers = [t["text"] for t in shown_rounds("en", reliable, 5) if t["role"] == "assistant"]
        assert sorted(answers) == ["A", "A", "B", "B"]
