"""12.7's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter12_vlm_interpretability.exercises.part7_dense_vision_features.tests")
S = importlib.import_module("chapter12_vlm_interpretability.exercises.part7_dense_vision_features.solutions")


def test_solutions_pass_every_test():
    tests.test_patch_features(S.patch_features)
    tests.test_fit_pca(S.fit_pca, S.project_pca)
    tests.test_figure_ground_accuracy(S.figure_ground_accuracy)
    tests.test_warp_map(S.warp_map)
    tests.test_true_patches(S.true_patches, S.warp_map)
    tests.test_cosine_matches(S.cosine_matches)
    tests.test_mutual_matches(S.mutual_matches)
    tests.test_correspondence_accuracy(S.correspondence_accuracy)
    tests.test_norm_outliers(S.norm_outliers)
    tests.test_ridge_probe(S.ridge_probe)
    tests.test_find_pair(S.find_pair)
    tests.test_paired_probe(S.paired_probe)
    tests.test_paired_gap(S.paired_gap)
    tests.test_many_token_guesses(S.many_token_guesses)
    tests.test_prompt_point(S.prompt_point)
    tests.test_mask_iou(S.mask_iou)
    tests.test_replace_region(S.replace_region)
    tests.test_synthesise(S.synthesise)


def _patch_features_keeps_registers(model, pixels, pre_norm=False):
    """Wrong: drops only the class token, so register tokens leak into the grid."""
    out = model(pixel_values=pixels, output_hidden_states=pre_norm)
    tokens = out.hidden_states[-1] if pre_norm else out.last_hidden_state
    return tokens[:, 1:17].reshape(len(pixels), 4, 4, -1)


def _patch_features_ignores_pre_norm(model, pixels, pre_norm=False):
    """Wrong: always returns the post-norm output."""
    return S.patch_features(model, pixels, pre_norm=False)


def _pca_unsorted(x, k=3):
    """Wrong: smallest-variance directions first."""
    mean, comps = S.fit_pca(x, x.shape[1])
    return mean, comps[-k:].flip(0).flip(0)


def _fg_plain_accuracy(proj, mask):
    """Wrong: plain accuracy instead of balanced accuracy."""
    c_obj, c_bg = proj[mask].mean(0), proj[~mask].mean(0)
    called_obj = (proj - c_obj).norm(dim=-1) < (proj - c_bg).norm(dim=-1)
    return (called_obj == mask).float().mean()


def _warp_map_wrong_order(flip, crop, angle, n=16):
    """Wrong: rotates first and flips afterwards, which is a different warp."""
    c = (t.arange(n) + 0.5) / n - 0.5
    y, x = t.meshgrid(c, c, indexing="ij")
    a = math.radians(angle)
    rx, ry = math.cos(a) * x - math.sin(a) * y, math.sin(a) * x + math.cos(a) * y
    if flip:
        rx = -rx
    return 0.5 + crop * t.stack([rx, ry], -1)


def _warp_map_no_flip(flip, crop, angle, n=16):
    return S.warp_map(False, crop, angle, n)


def _true_patches_rounds(xy, n=16):
    """Wrong: rounds a location to the nearest cell centre instead of taking the cell that contains it."""
    x, y = xy[..., 0].reshape(-1), xy[..., 1].reshape(-1)
    valid = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
    col = (x * n).round().clamp(0, n - 1).long()
    row = (y * n).round().clamp(0, n - 1).long()
    return row * n + col, valid


def _cosine_by_dot(a, b):
    """Wrong: dot product, not cosine, so long vectors win."""
    sim = a @ b.T
    best = sim.max(dim=1)
    return best.indices, best.values


def _mutual_always(a, b):
    idx, _ = S.cosine_matches(a, b)
    return idx, t.ones(len(a), dtype=t.bool)


def _corr_ignores_valid(feat_warped, feat_orig, truth, valid, n=16, tol=1, mutual=False):
    return S.correspondence_accuracy(feat_warped, feat_orig, truth, t.ones_like(valid), n, tol, mutual)


def _corr_manhattan(feat_warped, feat_orig, truth, valid, n=16, tol=1, mutual=False):
    """Wrong: Manhattan distance, so diagonal neighbours miss."""
    idx, is_mutual = S.mutual_matches(feat_warped, feat_orig)
    keep = valid & is_mutual if mutual else valid
    hit = ((idx // n - truth // n).abs() + (idx % n - truth % n).abs()) <= tol
    return (hit[keep].float().mean() if keep.any() else t.tensor(0.0)), keep.float().mean()


def _outliers_mean(tokens, factor=2.5):
    """Wrong: the mean norm, which the giants drag up."""
    norms = tokens.norm(dim=-1)
    return norms > factor * norms.flatten(1).mean(1).view(-1, 1, 1)


def _outliers_global_median(tokens, factor=2.5):
    norms = tokens.norm(dim=-1)
    return norms > factor * norms.median()


def _ridge_penalises_intercept(x_train, y_train, x_test, lam=10.0):
    x = t.cat([x_train, t.ones(len(x_train), 1)], 1).double()
    w = t.linalg.solve(x.T @ x + lam * t.eye(x.shape[1], dtype=t.float64), x.T @ y_train.double())
    return (t.cat([x_test, t.ones(len(x_test), 1)], 1).double() @ w).float()


def _pair_with(ratio, patches, clean, factor=2.5, ordinary=1.5, near=None, usable=None, key=None):
    """`find_pair` with one rule replaced; with no replacement it is a second correct solution, written differently."""
    n = len(ratio)
    cells = [(r, c) for r in range(n) for c in range(n)]
    giants = [cell for cell in cells if clean[cell] and ratio[cell] > factor]
    if not giants:
        return None
    giant = max(giants, key=lambda cell: float(ratio[cell]))
    near = near or (lambda a, b: a != b and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1)
    usable = usable or (lambda cell: bool(clean[cell]) and float(ratio[cell]) < ordinary)
    key = key or (lambda cell: float((patches[cell] - patches[giant]).norm()))
    options = [cell for cell in cells if near(giant, cell) and usable(cell)]
    return (giant, min(options, key=key)) if options else None


def _pair_as_tensors(ratio, patches, clean, factor=2.5, ordinary=1.5):
    """Right: the same cells, but returned as tensors instead of tuples of ints."""
    pair = S.find_pair(ratio, patches, clean, factor, ordinary)
    return None if pair is None else (t.tensor(pair[0]), t.tensor(pair[1]))


def _pair_no_diagonals(ratio, patches, clean, factor=2.5, ordinary=1.5):
    return _pair_with(ratio, patches, clean, factor, ordinary, near=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1)


def _pair_anywhere(ratio, patches, clean, factor=2.5, ordinary=1.5):
    """Wrong: the most similar patch of the whole photo, not of the neighbourhood."""
    return _pair_with(ratio, patches, clean, factor, ordinary, near=lambda a, b: a != b)


def _pair_twin_may_touch_object(ratio, patches, clean, factor=2.5, ordinary=1.5):
    return _pair_with(ratio, patches, clean, factor, ordinary, usable=lambda cell: float(ratio[cell]) < ordinary)


def _pair_twin_may_be_giant(ratio, patches, clean, factor=2.5, ordinary=1.5):
    return _pair_with(ratio, patches, clean, factor, ordinary, usable=lambda cell: bool(clean[cell]))


def _pair_giant_may_touch_object(ratio, patches, clean, factor=2.5, ordinary=1.5):
    return S.find_pair(ratio, patches, clean, factor, ordinary) if clean.flatten()[ratio.argmax()] else None


def _pair_wraps_around(ratio, patches, clean, factor=2.5, ordinary=1.5):
    """Wrong: neighbours in the flattened grid, so the last column touches the first."""
    n = len(ratio)
    return _pair_with(ratio, patches, clean, factor, ordinary, near=lambda a, b: a != b and abs((a[0] - b[0]) * n + a[1] - b[1]) in (1, n - 1, n, n + 1))


def _paired_scores_fit_photos(x_a, x_b, y, is_fit, lam=10.0):
    return tuple(S.ridge_probe(x[is_fit], y[is_fit], x[is_fit], lam).argmax(1) for x in (x_a, x_b))


def _paired_fits_on_everything(x_a, x_b, y, is_fit, lam=10.0):
    """Wrong: the test photos are in the training set."""
    return tuple(S.ridge_probe(x, y, x[~is_fit], lam).argmax(1) for x in (x_a, x_b))


def _paired_one_probe_for_both(x_a, x_b, y, is_fit, lam=10.0):
    x, yy = t.cat([x_a[is_fit], x_b[is_fit]]), t.cat([y[is_fit], y[is_fit]])
    return tuple(S.ridge_probe(x, yy, z[~is_fit], lam).argmax(1) for z in (x_a, x_b))


def _paired_first_probe_only(x_a, x_b, y, is_fit, lam=10.0):
    return tuple(S.ridge_probe(x_a[is_fit], y[is_fit], x[~is_fit], lam).argmax(1) for x in (x_a, x_b))


def _gap_unpaired(a, b, n_draws=4000, seed=0):
    """Wrong: resamples the two scores on their own, which forgets that they come from the same photos."""
    g = t.Generator().manual_seed(seed)
    a, b = a.float(), b.float()
    draw = lambda v: v[t.randint(len(v), (n_draws, len(v)), generator=g)].mean(1)  # noqa: E731
    low, high = (draw(a) - draw(b)).quantile(t.tensor([0.025, 0.975])).tolist()
    return (a.mean() - b.mean()).item(), low, high


def _gap_reversed(a, b, n_draws=4000, seed=0):
    return S.paired_gap(b, a, n_draws, seed)


def _gap_without_replacement(a, b, n_draws=4000, seed=0):
    gap = (a.float() - b.float()).mean().item()
    return gap, gap, gap


def _gap_standard_deviation(a, b, n_draws=4000, seed=0):
    """Wrong: the spread of single photos, not of the mean."""
    d = a.float() - b.float()
    return d.mean().item(), (d.mean() - 1.96 * d.std()).item(), (d.mean() + 1.96 * d.std()).item()


def _gap_ninety_percent(a, b, n_draws=4000, seed=0):
    """Wrong: a 90% interval."""
    d = a.float() - b.float()
    draws = d[t.randint(len(d), (n_draws, len(d)), generator=t.Generator().manual_seed(seed))].mean(1)
    low, high = draws.quantile(t.tensor([0.05, 0.95])).tolist()
    return d.mean().item(), low, high


def _gap_numpy(a, b, n_draws=4000, seed=0):
    """Right, in numpy, with another random generator."""
    d = a.numpy().astype(float) - b.numpy().astype(float)
    rng = np.random.default_rng(seed)
    draws = np.array([rng.choice(d, len(d)).mean() for _ in range(n_draws)])
    return d.mean(), np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def _many_by_loop(tokens, usable, y, x_test, k, lam=10.0, seed=0):
    """Right: photo by photo, with another way to draw."""
    g = t.Generator().manual_seed(seed)
    xs, ys = [], []
    for i in range(len(tokens)):
        cells = t.where(usable[i])[0]
        cells = cells[t.randperm(len(cells), generator=g)[:k]]
        xs.append(tokens[i, cells])
        ys.append(y[i].expand(len(cells), -1))
    return S.ridge_probe(t.cat(xs), t.cat(ys), x_test, lam).argmax(1)


def _many_ignores_usable(tokens, usable, y, x_test, k, lam=10.0, seed=0):
    return S.many_token_guesses(tokens, t.ones_like(usable), y, x_test, k, lam, seed)


def _many_takes_the_first(tokens, usable, y, x_test, k, lam=10.0, seed=0):
    return S.many_token_guesses(tokens, usable & (usable.cumsum(1) <= k), y, x_test, k, lam, seed)


def _many_averages(tokens, usable, y, x_test, k, lam=10.0, seed=0):
    """Wrong: averages each photo's tokens, so the probe still sees one example per photo."""
    w = usable.float()[..., None]
    return S.ridge_probe((tokens * w).sum(1) / w.sum(1), y, x_test, lam).argmax(1)


def _many_uses_all(tokens, usable, y, x_test, k, lam=10.0, seed=0):
    return S.many_token_guesses(tokens, usable, y, x_test, usable.shape[1], lam, seed)


def _point_centroid(mask):
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def _iou_over_pred(pred, gt):
    return (pred & gt).sum((-2, -1)) / np.maximum(pred.sum((-2, -1)), 1)


def _replace_in_place(emb, donor, region):
    emb[region[:, None].expand_as(emb)] = donor[region[:, None].expand_as(donor)]
    return emb


def _replace_swaps_all(emb, donor, region):
    return t.where(region[:, None], donor, donor)


def _synthesise_no_update(feature_fn, target, shape, steps=200, lr=0.05, seed=0):
    """Wrong: never takes a step."""
    g = t.Generator().manual_seed(seed)
    return 0.5 * t.randn(shape, generator=g), [1.0] * steps


def _synthesise_matches_pixels(feature_fn, target, shape, steps=200, lr=0.05, seed=0):
    """Wrong: optimises the pixels towards the features' values, not the features."""
    g = t.Generator().manual_seed(seed)
    x = (0.5 * t.randn(shape, generator=g)).requires_grad_()
    opt = t.optim.Adam([x], lr=lr)
    losses = []
    for _ in range(steps):
        loss = (x**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return x.detach(), losses


WRONG = [
    (tests.test_synthesise, _synthesise_no_update),
    (tests.test_synthesise, _synthesise_matches_pixels),
    (tests.test_patch_features, _patch_features_keeps_registers),
    (tests.test_patch_features, _patch_features_ignores_pre_norm),
    (tests.test_figure_ground_accuracy, _fg_plain_accuracy),
    (tests.test_warp_map, _warp_map_wrong_order),
    (tests.test_warp_map, _warp_map_no_flip),
    (tests.test_cosine_matches, _cosine_by_dot),
    (tests.test_mutual_matches, _mutual_always),
    (tests.test_correspondence_accuracy, _corr_ignores_valid),
    (tests.test_correspondence_accuracy, _corr_manhattan),
    (tests.test_norm_outliers, _outliers_mean),
    (tests.test_norm_outliers, _outliers_global_median),
    (tests.test_ridge_probe, _ridge_penalises_intercept),
    (tests.test_find_pair, _pair_no_diagonals),
    (tests.test_find_pair, _pair_anywhere),
    (tests.test_find_pair, _pair_twin_may_touch_object),
    (tests.test_find_pair, _pair_twin_may_be_giant),
    (tests.test_find_pair, _pair_giant_may_touch_object),
    (tests.test_find_pair, _pair_wraps_around),
    (tests.test_paired_probe, _paired_scores_fit_photos),
    (tests.test_paired_probe, _paired_fits_on_everything),
    (tests.test_paired_probe, _paired_one_probe_for_both),
    (tests.test_paired_probe, _paired_first_probe_only),
    (tests.test_paired_gap, _gap_unpaired),
    (tests.test_paired_gap, _gap_reversed),
    (tests.test_paired_gap, _gap_without_replacement),
    (tests.test_paired_gap, _gap_standard_deviation),
    (tests.test_paired_gap, _gap_ninety_percent),
    (tests.test_many_token_guesses, _many_ignores_usable),
    (tests.test_many_token_guesses, _many_takes_the_first),
    (tests.test_many_token_guesses, _many_averages),
    (tests.test_many_token_guesses, _many_uses_all),
    (tests.test_prompt_point, _point_centroid),
    (tests.test_mask_iou, _iou_over_pred),
    (tests.test_replace_region, _replace_in_place),
    (tests.test_replace_region, _replace_swaps_all),
]


@pytest.mark.parametrize("test_fn,wrong", WRONG, ids=[w.__name__ for _, w in WRONG])
def test_wrong_variants_fail(test_fn, wrong):
    with pytest.raises(Exception):
        test_fn(wrong)


def test_wrong_true_patches_fails():
    with pytest.raises(AssertionError):
        tests.test_true_patches(_true_patches_rounds, S.warp_map)


def test_wrong_pca_order_fails():
    with pytest.raises(AssertionError):
        tests.test_fit_pca(_pca_unsorted, S.project_pca)


@pytest.mark.parametrize(
    "test_fn,right",
    [
        (tests.test_find_pair, _pair_with),
        (tests.test_find_pair, _pair_as_tensors),
        (tests.test_paired_gap, _gap_numpy),
        (tests.test_many_token_guesses, _many_by_loop),
    ],
    ids=lambda v: v.__name__,
)
def test_other_right_solutions_pass(test_fn, right):
    test_fn(right)


def test_the_interval_test_does_not_depend_on_the_random_draws():
    """A learner may draw differently, so a right solution has to pass with any seed."""
    for seed in range(15):
        tests.test_paired_gap(lambda a, b, seed=seed: _gap_numpy(a, b, seed=seed))
