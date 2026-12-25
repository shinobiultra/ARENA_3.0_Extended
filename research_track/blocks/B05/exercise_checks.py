"""Small checks for the five functions you write. None of them loads GPT-2."""

import itertools

import torch
from torch.testing import assert_close


def check_patch_heads(patch):
    output, donor = torch.randn(2, 5, 12, 64, generator=torch.Generator().manual_seed(0))
    before, source = output.clone(), donor.clone()
    patched = patch(output, donor, [6, 10])
    assert_close(output, before, msg="Your function changed `output` itself.")
    assert_close(donor, source, msg="Your function changed `donor` itself.")
    others = [head for head in range(12) if head not in (6, 10)]
    assert_close(
        patched[:, [6, 10]], donor[:, [6, 10]], msg="Heads 6 and 10 should be the donor's."
    )
    assert_close(patched[:, others], output[:, others], msg="The other heads should stay.")


def check_greedy_prune(prune):
    # C is essential. A and B do the same job, so either one can go but not both.
    a, b, c = (7, 0), (8, 0), (9, 0)

    def score(kept):
        return 0.5 * (c in kept) + 0.5 * (a in kept or b in kept)

    assert tuple(prune([a, b, c], score, 1.0)) == (b, c), "Visiting A first should leave B and C."
    assert tuple(prune([b, a, c], score, 1.0)) == (a, c), "Visiting B first should leave A and C."
    assert tuple(prune([c, a, b], score, 1.0)) == (b, c), "Return the kept heads in sorted order."
    assert tuple(prune([c, b, a], score, 0.5)) == (a,), (
        "A score equal to the threshold should pass."
    )


def check_mixed_direction(build):
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(12, 4, generator=generator)
    difference = torch.randn(12, generator=generator)
    gradient = matrix @ torch.randn(4, generator=generator)
    parts = build(difference, gradient, matrix)
    for name in ("silent", "active", "mixed"):
        assert_close(parts[name].norm(), torch.tensor(1.0), msg=f"`{name}` needs length 1.")
    zero = torch.zeros(4)
    assert_close(
        parts["silent"] @ matrix, zero, atol=1e-5, rtol=0, msg="`silent` writes something."
    )
    # The best silent direction has the largest overlap with the difference.
    basis = torch.linalg.svd(matrix)[0][:, 4:]
    overlap = (difference @ basis).norm()
    assert_close(parts["silent"] @ difference, overlap, msg="`silent` should follow `difference`.")
    assert_close(
        parts["active"], gradient / gradient.norm(), msg="`active` should be the gradient."
    )
    half = torch.tensor(0.5).sqrt()
    for name in ("silent", "active"):
        assert_close(parts["mixed"] @ parts[name], half, msg="`mixed` should weigh both equally.")


def check_edge_forecast(forecast):
    slope = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    changes = torch.tensor([[[2.0, 1.0], [-1.0, 1.0]], [[0.0, 1.0], [2.0, 0.0]]])
    seen = []

    def margin(delta):
        seen.append(delta.detach().clone())
        return 7 + (slope * delta + 10 * delta**2 + 4 * delta**3).sum(-1)

    predicted = forecast(margin, changes)
    assert all(not delta.any() for delta in seen), "Evaluate `margin` only at zero change."
    assert len(seen) == 1, "One forward and one backward pass are enough for every edge."
    expected = torch.tensor([[0.0, 2.5], [-2.0, 1.0]])
    assert_close(predicted.detach(), expected, msg="Multiply each change by the slope at zero.")


def check_rank_one_edit(edit):
    generator = torch.Generator().manual_seed(2)
    key, value = torch.randn(6, generator=generator), torch.randn(3, generator=generator)
    texts = torch.randn(40, 6, generator=generator) * torch.tensor([5.0, 1, 1, 1, 1, 0.2])
    moment = texts.T @ texts / len(texts)
    for second_moment in (None, moment):
        change = edit(key, value, second_moment)
        assert change.shape == (6, 3), "GPT-2 stores this matrix as [input, output]."
        assert_close(key @ change, value, msg="The edited key should write `value`.")

        def cost(matrix, second_moment=second_moment):
            return (matrix**2).sum() if second_moment is None else ((texts @ matrix) ** 2).sum()

        # Any other change that still writes `value` must cost more.
        for row, column in itertools.product(range(6), range(3)):
            other = torch.zeros(6, 3)
            other[row, column] = 0.1
            other -= torch.outer(key, key @ other) / (key @ key)
            assert cost(change) <= cost(change + other) + 1e-4, "A cheaper change exists."
