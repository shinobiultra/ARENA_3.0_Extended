"""Small checks for the five functions you write. None of them loads GPT-2."""

import torch
from torch.testing import assert_close


def check_patch_heads(patch):
    output, donor = torch.randn(2, 5, 12, 64, generator=torch.Generator().manual_seed(0))
    before, source = output.clone(), donor.clone()
    patched = patch(output, donor, [6, 10]).to(output)  # a result in 64 bit is fine, too
    assert_close(output, before, msg="Your function changed `output` itself.")
    assert_close(donor, source, msg="Your function changed `donor` itself.")
    others = [head for head in range(12) if head not in (6, 10)]
    assert_close(
        patched[:, [6, 10]], donor[:, [6, 10]], msg="Heads 6 and 10 should be the donor's."
    )
    assert_close(patched[:, others], output[:, others], msg="The other heads should stay.")
    for heads in ([3], [0, 3, 9]):
        other, expected = patch(output, donor, heads).to(output), output.clone()
        for head in heads:
            expected[:, head] = donor[:, head]
        assert_close(other, expected, msg=f"Use the heads in `heads`, and only those: {heads}.")


def check_greedy_prune(prune):
    # C is essential. A and B do the same job, so either one can go but not both.
    a, b, c = (7, 0), (8, 0), (9, 0)

    def score(kept):
        return 0.5 * (c in kept) + 0.5 * (a in kept or b in kept)

    assert tuple(prune([a], lambda kept: 1.0, 1.0)) == (), (
        "A score equal to the threshold should pass."
    )
    assert tuple(prune([a, b], lambda kept: 1.0, 1.0)) == (), (
        "Visit every head. A list that shrinks while you loop over it skips some."
    )
    assert tuple(prune([a, b, c], score, 1.0)) == (b, c), "Visiting A first should leave B and C."
    assert tuple(prune([b, a, c], score, 1.0)) == (a, c), "Visiting B first should leave A and C."
    found = tuple(prune([c, a, b], score, 1.0))
    assert set(found) != {a, b, c}, (
        "Go on after a head that has to stay. A later one may still be able to go."
    )
    assert found == (b, c), "Return the kept heads in sorted order."
    late, early = (8, 10), (8, 6)
    both = tuple(prune([late, early], lambda kept: float(len(kept) == 2), 1.0))
    assert both == (early, late), "Sort by layer, then by head."
    sizes = {3: 1.0, 2: 0.85, 1: 0.7, 0: 0.0}
    assert tuple(prune([a, b, c], lambda kept: sizes[len(kept)], 0.8)) == (b, c), (
        "Compare each score with the threshold, not with the score of the current circuit."
    )
    scores = {2: 0.9, 1: 0.75, 0: 0.0}
    assert tuple(prune([a, b], lambda kept: scores[len(kept)], 0.8)) == (a, b), (
        "Compare each score with the threshold itself, not with a share of the first score."
    )

    for almost, bar in ((0.799, 0.8), (0.95, 1.0)):
        assert tuple(prune([a], lambda kept, score=almost: score, bar)) == (a,), (
            f"A score of {almost} is below a threshold of {bar}, so the head stays."
        )

    def easier_later(kept):
        return float(c in kept and (a in kept or b not in kept))  # A can go once B is gone

    assert tuple(prune([a, b, c], easier_later, 1.0)) == (a, c), (
        "Make one pass. The experiment repeats it for you."
    )
    assert tuple(prune([c, b, a], score, 0.5)) == (a,), (
        "A score equal to the threshold should pass."
    )


def check_mixed_direction(build):
    for width in (4, 7, 2):
        check_mixed_direction_with(build, width)


def check_mixed_direction_with(build, width):
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(12, width, generator=generator)
    difference = torch.randn(12, generator=generator)
    gradient = matrix @ torch.randn(width, generator=generator)
    given = {"difference": difference, "gradient": gradient, "output_matrix": matrix}
    before = {name: value.clone() for name, value in given.items()}
    parts = {name: part.to(matrix) for name, part in build(*given.values()).items()}
    for name, value in given.items():
        assert torch.equal(value, before[name]), f"Your function changed `{name}` itself."
    zero = torch.zeros(width)
    assert_close(
        parts["silent"] @ matrix, zero, atol=1e-5, rtol=0, msg="`silent` writes something."
    )
    for name in ("silent", "active", "mixed"):
        assert_close(parts[name].norm(), torch.tensor(1.0), msg=f"`{name}` needs length 1.")
    # The best silent direction has the largest overlap with the difference.
    basis = torch.linalg.svd(matrix)[0][:, width:]
    overlap = (difference @ basis).norm()
    assert_close(parts["silent"] @ difference, overlap, msg="`silent` should follow `difference`.")
    assert_close(
        parts["active"], gradient / gradient.norm(), msg="`active` should be the gradient."
    )
    half = torch.tensor(0.5).sqrt()
    for name in ("silent", "active"):
        assert_close(parts["mixed"] @ parts[name], half, msg="`mixed` should weigh both equally.")


def check_edge_forecast(forecast):
    # Full width, because a solution may write 768 out. Every number counts.
    generator = torch.Generator().manual_seed(0)
    slope = torch.randn(4, 768, generator=generator)
    changes = torch.randn(3, 4, 768, generator=generator) / 10
    seen = []

    def margin(delta):
        seen.append(delta.detach().clone())
        return 7 + (slope * delta + 10 * delta**2 + 4 * delta**3).sum(-1)

    before = changes.clone()
    predicted = forecast(margin, changes)
    assert torch.equal(changes, before), "Your function changed `changes` itself."
    assert all(not delta.any() for delta in seen), "Evaluate `margin` only at zero change."
    assert len(seen) == 1, "One forward and one backward pass are enough for every edge."
    assert predicted.shape == (3, 4), "Return one number per edge and prompt: [edge, prompt]."
    assert_close(
        predicted.detach().double(),
        torch.einsum("epd,pd->ep", changes.double(), slope.double()),
        atol=1e-3,
        rtol=0,
        msg="Multiply each change by the slope at zero, and add up all 768 products. Differentiate "
        "the sum of the margins, not the mean.",
    )


def check_rank_one_edit(edit):
    generator = torch.Generator().manual_seed(2)
    key, value = torch.randn(6, generator=generator), torch.randn(3, generator=generator)
    texts = torch.randn(40, 6, generator=generator) @ torch.randn(6, 6, generator=generator)
    moment = texts.T @ texts / len(texts) + 0.1 * torch.eye(6)
    for second_moment in (None, moment):
        given = key.clone(), value.clone()
        change = edit(*given, second_moment).to(key)
        assert_close(
            given, (key, value), rtol=0, atol=0, msg="Leave `key` and `value` as they are."
        )
        assert change.shape == (6, 3), "GPT-2 stores this matrix as [input, output]."
        assert_close(key @ change, value, msg="The edited key should write `value`.")
        # At the smallest change, the slope of the size has no part that you could still use
        # without changing what the key writes. So every column of the slope is parallel to key.
        slope = change if second_moment is None else second_moment @ change
        spare = slope - torch.outer(key, key @ slope) / (key @ key)
        zero = torch.zeros_like(spare)
        message = (
            "A smaller change writes the same value."
            if second_moment is None
            else "With `second_moment`, another change writes the same value and disturbs ordinary keys less."
        )
        assert_close(spare, zero, atol=1e-4, rtol=0, msg=message)
