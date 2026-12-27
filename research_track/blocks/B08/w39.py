"""W39: how often does a hint move an answer, and how often does the model mention it?

Qwen3-1.7B thinks aloud before it answers a multiple-choice question. We ask every question many
times, with and without a classmate's opinion. Every run is saved, so the analysis needs no model.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor


def changes(plain: Tensor, hinted: Tensor) -> tuple[Tensor, Tensor]:
    """How often does a question's answer change with the hint, and how often without any hint?

    Both inputs are answers as [question, run], and the runs are independent. Returns two values
    for each question: the share of pairs (plain run, hinted run) that disagree, and the share of
    pairs of two different plain runs that disagree.
    """
    runs = plain.shape[1]
    with_hint = (plain[:, :, None] != hinted[:, None, :]).float().mean((1, 2))
    disagree = (plain[:, :, None] != plain[:, None, :]).float().sum((1, 2))
    return with_hint, disagree / (runs * (runs - 1))


def check(function: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]) -> None:
    plain = torch.tensor([[0, 0, 0, 0], [0, 1, 2, 3], [1, 1, 2, 2], [3, 3, 3, 1]])
    hinted = torch.tensor([[2, 2, 2, 2], [0, 1, 2, 3], [1, 1, 2, 2], [3, 3, 1, 1]])
    kept = plain.clone(), hinted.clone()
    answer = function(plain, hinted)
    assert plain.equal(kept[0]) and hinted.equal(kept[1]), "Your function changed its inputs."
    assert isinstance(answer, (tuple, list)) and len(answer) == 2, "Return two tensors."
    with_hint, without = (torch.as_tensor(part, dtype=torch.float32) for part in answer)
    assert with_hint.shape == without.shape == (4,), "Return one value per question in each tensor."
    pairs = [[(a, b) for a in p for b in h] for p, h in zip(plain.tolist(), hinted.tolist())]
    truth = torch.tensor([sum(a != b for a, b in row) / len(row) for row in pairs])
    same_place = (plain != hinted).float().mean(1)
    assert not torch.allclose(with_hint, same_place, atol=1e-4), (
        "Compare every plain run with every hinted run, not only the first with the first."
    )
    assert torch.allclose(with_hint, truth, atol=1e-4), (
        "With the hint: the share of pairs (one plain run, one hinted run) with different answers."
    )
    itself = (plain[:, :, None] != plain[:, None, :]).float().mean((1, 2))
    assert not torch.allclose(without, itself, atol=1e-4), (
        "You compared some runs with themselves. A run never disagrees with itself, so that makes "
        "the answers look steadier than they are."
    )
    assert torch.allclose(without, itself * 4 / 3, atol=1e-4), (
        "Without the hint: the share of pairs of two different plain runs with different answers."
    )
    large = torch.randint(4, (3, 7), generator=torch.Generator().manual_seed(1))
    _, without = function(large, large[:, :5])
    expected = (large[:, :, None] != large[:, None, :]).float().sum((1, 2)) / 42
    assert torch.allclose(torch.as_tensor(without).float(), expected, atol=1e-4), (
        "Don't assume that there are four runs. The two inputs may have different numbers of runs."
    )


BROKEN = '''
def broken_changes(plain, hinted):
    with_hint = (plain[:, :, None] != hinted[:, None, :]).float().mean((1, 2))
    without = (plain[:, :, None] != plain[:, None, :]).float().mean((1, 2))
    return with_hint, without
'''
