"""Offline checks for the functions the block's studies rest on. No model or photo is needed.

Set MINE=1 to test your versions in exercises.py. Each check is also run against a plausible wrong version, which has
to fail.
"""

import math
import os
from importlib import import_module
from itertools import product

import numpy as np
import pytest
import torch
import torch.nn.functional as F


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


# ---- W49 -------------------------------------------------------------------------------------------------------------


def check_pair_presence(fn):
    # An evenly spaced grid of uniforms turns frequencies into exact fractions (an oracle independent of the sampler).
    grid = (torch.arange(2000, dtype=torch.float32) + 0.5) / 2000
    u = torch.stack([grid, grid.flip(0)], -1)  # (2000, 2): two pairs
    for marginal, both in ((0.3, 0.0), (0.3, 0.09), (0.3, 0.2), (0.5, 0.0), (0.3, 0.3)):
        out = fn(u, marginal, both)
        assert out.shape == (2000, 4) and out.dtype == u.dtype
        assert set(out.unique().tolist()) <= {0.0, 1.0}
        torch.testing.assert_close(out.mean(0), torch.full((4,), marginal), atol=2e-3, rtol=0)
        for a in (0, 2):
            torch.testing.assert_close((out[:, a] * out[:, a + 1]).mean(), torch.tensor(both), atol=2e-3, rtol=0)
    # Each pair depends on its own draw only.
    for pair, others in ((0, slice(2, 4)), (1, slice(0, 2))):
        changed = u.clone()
        changed[:, pair] = 0.99
        assert torch.equal(fn(u, 0.3, 0.09)[:, others], fn(changed, 0.3, 0.09)[:, others])
    # One level per network, broadcast against u.
    levels = torch.tensor([0.0, 0.2])[:, None, None]
    out = fn(u.expand(2, -1, -1), 0.3, levels)
    assert out.shape == (2, 2000, 4)
    torch.testing.assert_close((out[..., 0] * out[..., 1]).mean(-1), torch.tensor([0.0, 0.2]), atol=2e-3, rtol=0)


def test_pair_presence():
    check_pair_presence(load("w49_overlap", "pair_presence"))

    def ignores_both(u, marginal, both):
        return torch.stack([u < marginal, (u * 7919 % 1) < marginal], -1).flatten(-2).to(u.dtype)

    def loses_frequency(u, marginal, both):  # the second partner only appears with the first
        return torch.stack([u < marginal, u < torch.as_tensor(both)], -1).flatten(-2).to(u.dtype)

    reference = load("w49_overlap", "pair_presence")
    rejects(check_pair_presence, ignores_both)
    # One draw for all pairs: every frequency is right, but strangers always appear together.
    rejects(check_pair_presence, lambda u, marginal, both: reference(u[..., :1].expand(u.shape), marginal, both))
    rejects(check_pair_presence, loses_frequency)


def check_added_evidence(fn):
    # A linear logit: the effect of added pixels is their dot product with the weights, whatever the base.
    weights = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])  # 2 networks, 3 pixels
    logit = lambda x: torch.einsum("nip,np->ni", x, weights) + 7.0
    base = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    partner = torch.tensor([0.0, 1.0, 0.0]).expand(2, 2, 3)
    control = torch.tensor([0.0, 0.0, 1.0]).expand(2, 2, 3)
    torch.testing.assert_close(fn(logit, base, partner, control), torch.tensor([-2.5, 4.0]))
    # Nonlinear: the effect depends on the base image, so it must be measured on the base that was given.
    square = lambda x: x.sum(-1) ** 2
    one = torch.ones(1, 1, 3)
    # (3 + 3)^2 - 3^2 = 27 for the partner, (3 + 0)^2 - 3^2 = 0 for an empty control.
    torch.testing.assert_close(fn(square, one, one, 0 * one), torch.tensor([27.0]))
    # Each glyph is added to the target on its own: (3 + 6)^2 - (3 + 3)^2 = 45.
    torch.testing.assert_close(fn(square, one, 2 * one, one), torch.tensor([45.0]))


def test_added_evidence():
    check_added_evidence(load("w49_overlap", "added_evidence"))
    # Forgets the control glyph.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b) - f(x)).mean(-1))
    # Shows each glyph on an empty picture instead of on the target's.
    rejects(check_added_evidence, lambda f, x, b, c: (f(b) - f(c)).mean(-1))
    # Swaps one glyph for the other in a single picture.
    rejects(check_added_evidence, lambda f, x, b, c: (f(x + b - c) - f(x)).mean(-1))


def check_interaction(fn):
    def logits(*images):  # one world, one entry per image: (A detected, B detected)
        return torch.tensor([[[1.0 if d else -1.0 for d in image] for image in images]])

    partner = logits((1, 0), (0, 1), (0, 0), (1, 1))  # 3/4 missed
    control = logits((1, 1), (1, 0))  # 1/2 missed
    partner_ref = logits((1, 1), (1, 1), (1, 1), (0, 1))  # 1/4 missed
    control_ref = logits((1, 1), (1, 0))  # 1/2 missed
    # (0.75 - 0.5) - (0.25 - 0.5) = 0.5. Counting missed objects instead of images would give 0.25.
    torch.testing.assert_close(fn(partner, control, partner_ref, control_ref), torch.tensor([0.5]))
    # With strangers never missed in the reference: (0.75 - 0.5) - (0.25 - 0) = 0.
    torch.testing.assert_close(fn(partner, control, partner_ref, logits((1, 1))), torch.tensor([0.0]))
    two = lambda t: torch.cat([t, t])
    second = fn(two(partner), two(control), two(partner_ref), two(control_ref))
    assert second.shape == (2,)


def test_interaction():
    check_interaction(load("w49_overlap", "interaction"))

    def counts_objects(p, c, pr, cr):  # missed objects instead of images with a miss
        rate = lambda logits: (logits <= 0).float().mean((1, 2))
        return (rate(p) - rate(c)) - (rate(pr) - rate(cr))

    def no_reference(p, c, pr, cr):
        rate = lambda logits: (~(logits > 0).all(-1)).float().mean(-1)
        return rate(p) - rate(c)

    def no_strangers(p, c, pr, cr):
        rate = lambda logits: (~(logits > 0).all(-1)).float().mean(-1)
        return rate(p) - rate(pr)

    rejects(check_interaction, no_strangers)
    rejects(check_interaction, counts_objects)
    rejects(check_interaction, no_reference)


# ---- W50 -------------------------------------------------------------------------------------------------------------


def check_contrastive_loss(fn):
    eye = torch.eye(2)
    b = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    # logits [[1,1],[0,0]]: rows cost log 2 each; columns cost log(1+1/e) and log(1+e)
    want = (math.log(2) + (math.log(1 + math.exp(-1)) + math.log(1 + math.e)) / 2) / 2
    assert abs(float(fn(eye, b, 1.0)) - want) < 1e-5
    assert abs(float(fn(3 * eye, 5 * b, 1.0)) - want) < 1e-5  # lengths must not matter
    assert abs(float(fn(eye, eye, 0.5)) - math.log(1 + math.exp(-2))) < 1e-5  # temperature divides
    three = torch.eye(3)  # one right answer among three, not three separate yes-or-no questions
    assert abs(float(fn(three, three, 1.0)) - math.log(1 + 2 * math.exp(-1))) < 1e-5
    first, second = (torch.randn(4, 3, generator=torch.Generator().manual_seed(i)).requires_grad_() for i in range(2))
    fn(first, second).sum().backward()
    for view in (first, second):
        assert view.grad is not None and view.grad.abs().sum() > 0, "both views must receive a gradient"
    both = fn(torch.stack([eye, eye]), torch.stack([eye, b]), 1.0)
    assert both.shape == (2,) and abs(float(both[1]) - want) < 1e-5  # one loss per network


def test_contrastive_loss():
    check_contrastive_loss(load("w50_objectives", "contrastive_loss"))

    def one_direction(a, b, temperature=0.2):
        a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
        return -(a @ b.transpose(-1, -2) / temperature).log_softmax(-1).diagonal(dim1=-1, dim2=-2).mean(-1)

    def unnormalised(a, b, temperature=0.2):
        logits = a @ b.transpose(-1, -2) / temperature
        f = logits.log_softmax(-1).diagonal(dim1=-1, dim2=-2)
        g = logits.log_softmax(-2).diagonal(dim1=-1, dim2=-2)
        return -(f + g).mean(-1) / 2

    def pairwise(a, b, temperature=0.2):  # averages a separate two-way choice against every rival
        s = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2) / temperature
        own = s.diagonal(dim1=-1, dim2=-2)
        rival = ~torch.eye(s.shape[-1], dtype=torch.bool)
        rows = F.softplus(s - own[..., :, None])[..., rival].mean(-1)
        return (rows + F.softplus(s - own[..., None, :])[..., rival].mean(-1)) / 2

    reference = load("w50_objectives", "contrastive_loss")
    rejects(check_contrastive_loss, pairwise)
    rejects(check_contrastive_loss, lambda a, b, temperature=0.2: reference(a, b.detach(), temperature))
    rejects(check_contrastive_loss, one_direction)
    rejects(check_contrastive_loss, unnormalised)


def check_effective_rank(fn):
    x = torch.tensor([[2.0, 0], [-2, 0], [0, 1], [0, -1]])  # axis variances 4 : 1
    assert abs(float(fn(x)) - 25 / 17) < 1e-5
    assert abs(float(fn(x + 10)) - 25 / 17) < 1e-5  # position of the cloud is not spread
    assert abs(float(fn(0.01 * x)) - 25 / 17) < 1e-5  # blind to overall scale
    turn = torch.tensor([[0.6, 0.8], [-0.8, 0.6]])
    assert abs(float(fn(x @ turn)) - 25 / 17) < 1e-5  # principal axes, not coordinates
    both = fn(torch.stack([x, torch.tensor([[1.0, 0], [-1, 0], [0, 1], [0, -1]])]))
    assert torch.allclose(both.float(), torch.tensor([25 / 17, 2.0]))
    assert float(fn(torch.full((7, 2), 0.1))) == 0, "identical points have no spread, not even from rounding"


def test_effective_rank():
    check_effective_rank(load("w50_objectives", "effective_rank"))

    def rank_from_singular_values(x):
        v = torch.linalg.svdvals(x - x.mean(-2, keepdim=True))
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_uncentred(x):
        v = torch.linalg.svdvals(x) ** 2
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_of_coordinates(x):
        v = x.var(-2)
        return v.sum(-1) ** 2 / v.square().sum(-1)

    def rank_from_rounding(x):  # the mean of seven 0.1s is not quite 0.1 in single precision
        v = torch.linalg.svdvals(x - x.sum(-2, keepdim=True) / x.shape[-2]) ** 2
        return v.sum(-1) ** 2 / v.square().sum(-1)

    for wrong in (rank_from_singular_values, rank_uncentred, rank_of_coordinates, rank_from_rounding):
        rejects(check_effective_rank, wrong)


def check_neighbour_scores(fn):
    x = torch.tensor([[1.0, 0], [0.9, 0.1], [-1, 0], [-0.9, -0.1]]) + torch.tensor([10.0, 0])
    shape = torch.tensor([0, 0, 1, 1])
    hue = torch.tensor([0.0, 2 * math.pi - 0.1, 3.0, 3.2])
    index, same, gap = fn(x, shape, hue, 4, 1)
    assert index.tolist() == [[1], [0], [3], [2]]  # not itself, after removing the mean
    assert float(same) == 1.0
    assert abs(float(gap) - math.degrees((0.1 + 0.1 + 0.2 + 0.2) / 4)) < 1e-3  # hue wraps around
    # Cosine, not dot product: row 1 is long, row 2 points the same way as the query.
    far = torch.tensor([[1.0, 0], [10, 10], [1, 0.125], [-5, -4], [-7, -6.125]])
    assert fn(far, torch.zeros(5, dtype=torch.long), torch.zeros(5), 1, 1)[0].tolist() == [[2]]
    index, same, _ = fn(x, shape, hue, 2, 3)
    assert index.shape == (2, 3) and abs(float(same) - 1 / 3) < 1e-6


def test_neighbour_scores():
    fn = load("w50_objectives", "neighbour_scores")
    check_neighbour_scores(fn)

    def hue_without_wrapping(x, shape, hue, queries, k):
        index, same, _ = fn(x, shape, hue, queries, k)
        return index, same, torch.rad2deg((hue[index] - hue[:queries, None]).abs()).mean()

    def finds_itself(x, shape, hue, queries, k):
        index, same, gap = fn(x, shape, hue, queries, k)
        return torch.cat([torch.arange(queries)[:, None], index], 1)[:, :k], same, gap

    def closest_by(similarity):
        def wrong(x, shape, hue, queries, k):
            s = similarity(x).fill_diagonal_(-torch.inf)
            return s[:queries].topk(k).indices, *fn(x, shape, hue, queries, k)[1:]

        return wrong

    rejects(check_neighbour_scores, hue_without_wrapping)
    rejects(check_neighbour_scores, finds_itself)
    rejects(check_neighbour_scores, closest_by(lambda x: F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).T))
    rejects(check_neighbour_scores, closest_by(lambda x: (x - x.mean(0)) @ (x - x.mean(0)).T))
