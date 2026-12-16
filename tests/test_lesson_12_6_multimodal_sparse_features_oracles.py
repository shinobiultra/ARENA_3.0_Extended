"""12.6's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter12_vlm_interpretability.exercises.part6_multimodal_sparse_features.tests")
S = importlib.import_module("chapter12_vlm_interpretability.exercises.part6_multimodal_sparse_features.solutions")


def _patch_masks_background_is_not_inside(cover, concept, min_cover=0.5):
    """Wrong: background is everything that isn't inside, so other objects count as background."""
    inside = cover[:, concept] >= min_cover
    return inside, ~inside


def _patch_masks_any_overlap(cover, concept, min_cover=0.5):
    """Wrong: a token with any overlap counts as inside."""
    return cover[:, concept] > 0, cover.max(dim=1).values < 0.01


def _word_position_trailing_space(tokenizer, template, word):
    """Wrong: counts the prefix with its trailing space, which tokenises as an extra token."""
    return len(tokenizer.encode(template.split("{}")[0], add_special_tokens=False))


def _word_position_off_by_one(tokenizer, template, word):
    """Wrong: counts from 1."""
    return len(tokenizer.encode(template.split("{}")[0].rstrip(), add_special_tokens=False)) + 1


def _derange_random_permutation(n, seed=0):
    """Wrong: a random permutation, which usually has a fixed point somewhere."""
    return t.randperm(n, generator=t.Generator().manual_seed(seed))


def _derange_identity_shift_not_seeded(n, seed=0):
    """Wrong: not reproducible."""
    return t.randperm(n).roll(1)[t.randperm(n)]


def _topk_no_relu(x, W_enc, b_enc, b_pre, k):
    pre = (x - b_pre) @ W_enc + b_enc
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, values)


def _topk_no_pre_bias(x, W_enc, b_enc, b_pre, k):
    pre = x @ W_enc + b_enc
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


def _topk_by_magnitude(x, W_enc, b_enc, b_pre, k):
    pre = (x - b_pre) @ W_enc + b_enc
    indices = pre.abs().topk(k, dim=-1).indices
    return t.zeros_like(pre).scatter(-1, indices, F.relu(pre.gather(-1, indices)))


def _ev_uncentred(target, pred):
    return 1 - ((target - pred).pow(2).sum() / target.pow(2).sum()).item()


def _ev_per_row_mean(target, pred):
    return 1 - ((target - pred).pow(2).sum() / (target - target.mean(1, keepdim=True)).pow(2).sum()).item()


def _fit_ignores_target(x, target, **kwargs):
    return S.fit_sparse(x, x, **kwargs)


def _share_of_sums(z_img, z_txt):
    a, b = z_img.sum(0), z_txt.sum(0)
    return a / (a + b)


def _concept_score_hit_rate_only(active, positive, negative):
    return active[positive].float().mean(0)


def _crossmodal_mean(score_img, score_txt):
    return (score_img + score_txt) / 2


def _crosscoder_encode_x_only(x, y, W_x, W_y, b, k):
    pre = x @ W_x + b
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


def _crosscoder_loss_separate(x, y, x_hat, y_hat):
    fx = (x - x_hat).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
    fy = (y - y_hat).pow(2).sum() / (y - y.mean(0)).pow(2).sum()
    return (fx + fy) / 2


def _relative_norm_squared(D_x, D_y):
    a, b = D_x.pow(2).sum(-1), D_y.pow(2).sum(-1)
    return a / (a + b)


def _attribution_without_activation(z, grad, W_dec):
    return (grad @ W_dec.T).expand_as(z).clone()


def _ablate_rebuild_from_code(h, z, W_dec, features):
    """Wrong: rebuilds the stream from the remaining code, throwing away the SAE's error term."""
    keep = z.clone()
    keep[:, features] = 0
    return keep @ W_dec


def _ablate_zero_the_positions(h, z, W_dec, features):
    """Wrong: zeroes the whole stream where the features are active."""
    return t.where((z[:, features] > 0).any(-1, keepdim=True), t.zeros_like(h), h)


CASES = [
    ("patch_masks", S.patch_masks, [_patch_masks_background_is_not_inside, _patch_masks_any_overlap]),
    ("word_position", S.word_position, [_word_position_trailing_space, _word_position_off_by_one]),
    ("derange", S.derange, [_derange_random_permutation, _derange_identity_shift_not_seeded]),
    ("topk_encode", S.topk_encode, [_topk_no_relu, _topk_no_pre_bias, _topk_by_magnitude]),
    ("explained_variance", S.explained_variance, [_ev_uncentred, _ev_per_row_mean]),
    ("fit_sparse", S.fit_sparse, [_fit_ignores_target]),
    ("modality_share", S.modality_share, [_share_of_sums]),
    ("concept_score", S.concept_score, [_concept_score_hit_rate_only]),
    ("crossmodal_score", S.crossmodal_score, [_crossmodal_mean]),
    ("crosscoder_encode", S.crosscoder_encode, [_crosscoder_encode_x_only]),
    ("crosscoder_loss", S.crosscoder_loss, [_crosscoder_loss_separate]),
    ("relative_decoder_norm", S.relative_decoder_norm, [_relative_norm_squared]),
    ("feature_attribution", S.feature_attribution, [_attribution_without_activation]),
    ("ablate_features", S.ablate_features, [_ablate_rebuild_from_code, _ablate_zero_the_positions]),
]


@pytest.mark.parametrize("name, solution, _wrong", CASES, ids=[c[0] for c in CASES])
def test_solution_passes(name, solution, _wrong):
    getattr(tests, f"test_{name}")(solution)


@pytest.mark.parametrize(
    "name, wrong",
    [(name, wrong) for name, _solution, wrongs in CASES for wrong in wrongs],
    ids=[f"{name}-{wrong.__name__.lstrip('_')}" for name, _solution, wrongs in CASES for wrong in wrongs],
)
def test_wrong_variant_fails(name, wrong):
    with pytest.raises((AssertionError, TypeError, RuntimeError, ValueError)):
        getattr(tests, f"test_{name}")(wrong)
