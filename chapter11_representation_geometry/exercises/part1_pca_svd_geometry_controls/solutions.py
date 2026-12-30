# %%


MAIN = __name__ == "__main__"

# %%

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython import get_ipython
from IPython.display import display
from jaxtyping import Float
from sklearn.manifold import TSNE
from typing import Callable
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part1_pca_svd_geometry_controls import (
    tests,
    utils,
)

if MAIN:
    t.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

def fit_pca(x: t.Tensor, components: int):
    """Return training mean, orthonormal column basis and total-variance fractions."""
    if x.ndim != 2 or x.shape[0] < 2 or not 1 <= components <= min(x.shape):
        raise ValueError("PCA needs at least two rows and a feasible component count.")
    mean = x.mean(0)
    _, singular, vh = t.linalg.svd(x - mean, full_matrices=False)
    energy = singular.square()
    if energy.sum() <= 0:
        raise ValueError("Constant observations have no explained-variance ratio.")
    return mean, vh[:components].T, energy[:components] / energy.sum()
if MAIN:


    tests.test_pca_fits_only_training_and_preserves_total_variance(fit_pca)

# %%

def circular_coordinates(labels: t.Tensor, period: int):
    """Monday and January have phase zero; adjacent classes differ by 2π/period."""
    if period < 3:
        raise ValueError('A circular family needs at least three distinct classes.')
    angle = labels * (2 * t.pi / period)
    return t.stack((angle.cos(), angle.sin()), -1)


def angular_predictions(coordinates: t.Tensor, period: int):
    """Nearest unit-circle class by angle; an exactly zero vector abstains as -1."""
    if coordinates.shape[-1] != 2 or period < 3:
        raise ValueError('Use two coordinates and period >= 3.')
    angle = t.atan2(coordinates[..., 1], coordinates[..., 0])
    prediction = t.round(angle * period / (2 * t.pi)).long().remainder(period)
    return t.where(coordinates.square().sum(-1) > 0, prediction, -1)


def center_template_grid(grid: t.Tensor):
    """Subtract each template's complete class-balanced batch mean.

This uses all examples in that batch. On a held-out template it is an explicit
transductive operation, not a preprocessing transform fitted on training data.
"""
    if grid.ndim != 3 or grid.shape[1] < 2:
        raise ValueError('Expected [templates, classes, width] with at least two classes.')
    return grid - grid.mean(1, keepdim=True)
if MAIN:


    tests.test_angles_wrap_around_and_zero_abstains(circular_coordinates, angular_predictions)
    tests.test_template_centering_is_explicitly_transductive(circular_coordinates, center_template_grid)

# %%

if MAIN:
    generator = t.Generator().manual_seed(1101)
    rotation = t.linalg.qr(t.randn(8, 8, generator=generator, dtype=t.float64)).Q
    calendar = circular_coordinates(t.arange(7, dtype=t.float64), 7)
    residual = t.cat((calendar, t.zeros(7, 6, dtype=t.float64)), dim=1) @ rotation.T
    offsets = (
        t.tensor(
            [
                [0.0, 0.0, 7.0, -4.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -5.0, 8.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 11.0, 6.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=t.float64,
        )
        @ rotation.T
    )
    grid = residual[None] + offsets[:, None]
    centered = center_template_grid(grid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, values, title in zip(
        axes,
        [grid, centered],
        ["Template offsets dominate", "Balanced template centering"],
        strict=True,
    ):
        mean, basis, variance = fit_pca(values[:2].flatten(0, 1), 2)
        projected = (values - mean) @ basis
        for i, marker in enumerate(["o", "s", "X"]):
            ax.scatter(
                projected[i, :, 0],
                projected[i, :, 1],
                c=np.arange(7),
                cmap="tab10",
                vmin=0,
                vmax=9,
                marker=marker,
                s=65,
                edgecolor="black",
                label="held-out batch" if i == 2 else f"train template {i}",
            )
        ax.set(title=title, xlabel=f"PC1 ({variance[0]:.0%})", ylabel=f"PC2 ({variance[1]:.0%})")
        ax.legend(fontsize=8)
    axes[1].set_aspect("equal", adjustable="box")
    plt.show()

# %%

def fit_ridge_coordinates(x: t.Tensor, targets: t.Tensor, ridge: float = 0.0):
    """Affine least squares; intercept is not penalized, penalty is ridge * ||W||²."""
    if x.ndim != 2 or targets.ndim != 2 or x.shape[0] != targets.shape[0] or ridge < 0:
        raise ValueError("Use paired observation matrices and nonnegative ridge.")
    mean, bias = x.mean(0), targets.mean(0)
    centered, values = x - mean, targets - bias
    if ridge == 0:
        weights = t.linalg.lstsq(
            centered, values, driver="gelsd" if x.device.type == "cpu" else "gels"
        ).solution
    else:
        weights = t.linalg.solve(
            centered.T @ centered + ridge * t.eye(x.shape[1], device=x.device, dtype=x.dtype),
            centered.T @ values,
        )
    return mean, weights, bias


def coordinate_r2(targets: t.Tensor, predictions: t.Tensor):
    """Joint coordinate R², relative to the observed target mean; may be negative."""
    if targets.shape != predictions.shape:
        raise ValueError("Prediction and target inventories must match.")
    denominator = (targets - targets.mean(0)).square().sum()
    if denominator <= 0:
        raise ValueError("R² is undefined when targets have no variation.")
    return 1 - (targets - predictions).square().sum() / denominator
if MAIN:


    tests.test_ridge_has_unpenalized_intercept_and_known_shrinkage(fit_ridge_coordinates, coordinate_r2)
    tests.test_least_squares_repeated_fits_and_rank_deficiency(fit_ridge_coordinates)

# %%

def knn_predictions(train: t.Tensor, labels: t.Tensor, test: t.Tensor, k: int = 3):
    """Euclidean kNN; deterministic nearest-row and lowest-label tie breaking."""
    if not 1 <= k <= len(train) or labels.shape != (len(train),):
        raise ValueError('Use one label per training row and a valid neighbor count.')
    classes, encoded = labels.unique(sorted=True, return_inverse=True)
    neighbors = t.cdist(test, train).argsort(dim=-1, stable=True)[:, :k]
    votes = t.nn.functional.one_hot(encoded[neighbors], len(classes)).sum(1)
    return classes[votes.argmax(-1)]


def cyclic_distance_agreement(class_points: t.Tensor):
    """Correlation of pair distances with chronological circle chord distances.

Class identities, not individual prompt rows, are the permutation unit. A high
score can support periodic order; ID classification alone cannot.
"""
    count = class_points.shape[0]
    if count < 4:
        raise ValueError('Use at least four ordered class centroids.')
    target = circular_coordinates(t.arange(count, device=class_points.device, dtype=class_points.dtype), count)
    observed, expected = t.pdist(class_points), t.pdist(target)
    a, b = observed - observed.mean(), expected - expected.mean()
    denominator = a.norm() * b.norm()
    if denominator <= 0:
        raise ValueError('Distance agreement is undefined for a constant distance pattern.')
    return (a @ b) / denominator


def cyclic_permutation_test(class_points: t.Tensor, permutations: t.Tensor):
    """One-sided Monte Carlo null including the observed arrangement via +1."""
    count = class_points.shape[0]
    if permutations.ndim != 2 or permutations.shape[1] != count or not len(permutations):
        raise ValueError('Each null must permute every class exactly once.')
    expected = t.arange(count, device=permutations.device).expand_as(permutations)
    if not t.equal(permutations.sort(-1).values, expected):
        raise ValueError('Each null must permute every class exactly once.')
    observed = cyclic_distance_agreement(class_points)
    null = t.stack([cyclic_distance_agreement(class_points[order]) for order in permutations])
    probability = (1 + (null >= observed - 1e-7).sum()) / (1 + len(null))
    return observed, null, probability
if MAIN:


    tests.test_calendar_order_null_is_distinct_from_class_identification(circular_coordinates, cyclic_distance_agreement, knn_predictions, cyclic_permutation_test)

# %%

if MAIN:
    orders = t.stack([t.randperm(7, generator=generator) for _ in range(256)])
    observed, null, probability = cyclic_permutation_test(residual, orders)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].scatter(calendar[:, 0], calendar[:, 1], c=np.arange(7), cmap="tab10", vmin=0, vmax=9, s=80)
    for i, day in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        axes[0].annotate(day, calendar[i], xytext=(6, 5), textcoords="offset points")
    axes[0].set(
        title="Known chronological order",
        aspect="equal",
        xlabel="cosine coordinate",
        ylabel="sine coordinate",
    )
    axes[1].hist(null.numpy(), bins=20, color="#8a9eb2", label="Class-order permutations")
    axes[1].axvline(float(observed), color="#bf4c28", linewidth=2, label="Chronological order")
    axes[1].set(
        title=f"Identity survives every permutation; order does not\np = {float(probability):.4f}",
        xlabel="Correlation with chronological chord distances",
        ylabel="Null arrangements",
    )
    axes[1].legend(fontsize=8)
    plt.show()

# %%

def neighborhood_scores(high: t.Tensor, low: t.Tensor, k: int = 5):
    """Trustworthiness (intrusions) and continuity (missing true neighbors)."""
    count = len(high)
    if len(low) != count or not 1 <= k < count / 2:
        raise ValueError("Use aligned rows and 1 <= k < n/2.")

    def ranks(points):
        distances = t.cdist(points, points)
        distances.fill_diagonal_(float("inf"))
        order = distances.argsort(dim=-1, stable=True)
        rank = t.empty_like(order)
        rank.scatter_(1, order, t.arange(1, count + 1, device=points.device).expand(count, -1))
        return rank

    original, projected = ranks(high), ranks(low)
    intrusion = t.where(projected <= k, (original - k).clamp_min(0), 0).sum()
    missing = t.where(original <= k, (projected - k).clamp_min(0), 0).sum()
    factor = 2 / (count * k * (2 * count - 3 * k - 1))
    return 1 - factor * intrusion, 1 - factor * missing
if MAIN:


    tests.test_neighborhood_ranks_match_independent_library_and_duality(neighborhood_scores)

# %%

def fit_procrustes(source: t.Tensor, target: t.Tensor):
    """Fit centered row-vector orthogonal alignment; reflections are permitted."""
    if source.shape != target.shape or source.ndim != 2:
        raise ValueError("Align the same observations in equal-dimensional spaces.")
    source_mean, target_mean = source.mean(0), target.mean(0)
    u, _, vh = t.linalg.svd((source - source_mean).T @ (target - target_mean))
    return source_mean, target_mean, u @ vh
if MAIN:


    tests.test_procrustes_recovers_rotation_reflection_and_translation(fit_procrustes)

# %%

def replace_coordinates(activations: t.Tensor, mean: t.Tensor, basis: t.Tensor,
                        weights: t.Tensor, bias: t.Tensor, target: t.Tensor):
    """Minimum-L2 change satisfying the fitted PCA-coordinate probe.

The PCA basis must have orthonormal columns, and the probe must have full
column rank. Nothing outside the probe's column space is changed. Satisfying
this equation alone does not establish the model uses these coordinates.
"""
    if basis.ndim != 2 or weights.ndim != 2 or basis.shape[1] != weights.shape[0]:
        raise ValueError('Basis [width,k] and weights [k,coordinates] must align.')
    if not t.allclose(basis.T @ basis, t.eye(basis.shape[1], device=basis.device, dtype=basis.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError('Minimum-norm coordinates require an orthonormal PCA basis.')
    if t.linalg.matrix_rank(weights) != weights.shape[1]:
        raise ValueError('Every requested coordinate must be independently controllable.')
    prediction = (activations - mean) @ basis @ weights + bias
    correction = (target - prediction) @ t.linalg.pinv(weights) @ basis.T
    return activations + correction


def replace_subspace(activations: t.Tensor, donor: t.Tensor, basis: t.Tensor):
    """Copy only donor coordinates in an orthonormal column basis."""
    if not t.allclose(basis.T @ basis, t.eye(basis.shape[1], device=basis.device, dtype=basis.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError('A donor subspace needs an orthonormal column basis.')
    return activations + (donor - activations) @ basis @ basis.T
if MAIN:


    tests.test_minimum_norm_coordinate_edit_matches_constraint_solution(replace_coordinates)
    tests.test_donor_subspace_does_not_copy_complement(replace_subspace)
    tests.test_exact_ring_plane_changes_answer_and_preserves_nuisance(circular_coordinates, fit_pca, fit_ridge_coordinates, replace_coordinates, replace_subspace)

# %%

if MAIN:
    mean, basis, _ = fit_pca(residual, 2)
    probe_mean, weights, bias = fit_ridge_coordinates((residual - mean) @ basis, calendar)
    bias = bias - probe_mean @ weights
    receiver = residual + 19 * rotation[:, 2]
    desired = circular_coordinates((t.arange(7, dtype=t.float64) + 3) % 7, 7)
    patched = replace_coordinates(receiver, mean, basis, weights, bias, desired)
    wrong_plane = replace_subspace(receiver, residual.roll(-3, 0), rotation[:, 2:4])


    # This exact model reads calendar phase in one head and an unrelated scalar in another.
    def calendar_logits(h):
        return (h @ rotation[:, :2]) @ calendar.T


    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, h, title in zip(
        axes,
        [receiver, patched, wrong_plane],
        ["Original residual", "Discovered calendar plane: +3 days", "Orthogonal rank-two control"],
        strict=True,
    ):
        image = ax.imshow(calendar_logits(h).numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.grid(False)
        ax.set(
            title=title, xlabel="Answer class", ylabel="Original day", xticks=range(7), yticks=range(7)
        )
        for i, answer in enumerate(calendar_logits(h).argmax(-1)):
            ax.text(int(answer), i, "×", ha="center", va="center", fontsize=16, color="white")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Exact-model answer logit")
    plt.show()
    print(
        "Unrelated coordinate after the calendar edit:",
        (patched @ rotation[:, 2]).round(decimals=6).tolist(),
    )

# %%

if MAIN:
    PLAY_ANGLE_DEGREES = 100
    PLAY_RADIUS = 1.0
    phase = t.tensor(PLAY_ANGLE_DEGREES * np.pi / 180, dtype=t.float64)
    target = PLAY_RADIUS * t.stack((phase.cos(), phase.sin()))
    played = replace_coordinates(receiver[:1], mean, basis, weights, bias, target)
    probabilities = calendar_logits(played).softmax(-1)[0]
    plt.figure(figsize=(8, 3.3))
    positions = np.arange(7)
    plt.bar(
        positions - 0.22,
        calendar_logits(receiver[:1]).softmax(-1)[0].numpy(),
        width=0.22,
        label="Original",
        color="#8a9eb2",
    )
    plt.bar(positions, probabilities.numpy(), width=0.22, label="Coordinate edit", color="#bf4c28")
    plt.bar(
        positions + 0.22,
        calendar_logits(wrong_plane[:1]).softmax(-1)[0].numpy(),
        width=0.22,
        label="Orthogonal-plane control",
        color="#487d9b",
    )
    plt.legend(fontsize=8)
    plt.xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    plt.ylabel("Exact-model answer probability")
    plt.title(
        f"Angle {PLAY_ANGLE_DEGREES}° | radius {PLAY_RADIUS} | unrelated coordinate {float(played @ rotation[:, 2]):.2f}"
    )
    plt.tight_layout()
    plt.show()

# %%

def gather_token_positions(hidden: t.Tensor, positions: t.Tensor, attention_mask: t.Tensor):
    """Read one explicitly aligned real token per row; reject padding positions."""
    batch, length = hidden.shape[:2]
    if positions.shape != (batch,) or attention_mask.shape != (batch, length):
        raise ValueError('Supply one position per row and the matching padding mask.')
    if (positions < 0).any() or (positions >= length).any():
        raise ValueError('Selected token position is outside the sequence.')
    row = t.arange(batch, device=hidden.device)
    if not attention_mask[row, positions].bool().all():
        raise ValueError('Never treat padding as a semantic token.')
    return hidden[row, positions]


def forward_with_residual_replacement(model, block, encoded, positions, replacement):
    """Replace the input residual to one native decoder block for one forward pass.

`positions` names the semantic token independently in every padded row. The
hook always gets removed, even if the model raises; caller controls inference
and model mode. Returning logits keeps scoring choices visible to the learner.
"""
    def hook(module, args):
        hidden = args[0]
        current = gather_token_positions(hidden, positions, encoded['attention_mask'])
        if current.shape != replacement.shape:
            raise ValueError('Replacement must match [batch, residual width].')
        modified = hidden.clone()
        modified[t.arange(len(hidden), device=hidden.device), positions] = replacement.to(hidden)
        return (modified, *args[1:])
    handle = block.register_forward_pre_hook(hook)
    try:
        return model(**encoded, use_cache=False).logits
    finally:
        handle.remove()
if MAIN:


    tests.test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks(forward_with_residual_replacement)

# %%

def mean_ablate_coordinates(mean: t.Tensor, basis: t.Tensor, weights: t.Tensor,
                           bias: t.Tensor, target: t.Tensor):
    """Set fitted coordinates; replace the entire complement by its training mean.

Unlike replace_coordinates, this deliberately discards receiver information
outside the fitted plane. Compare against mean ablation alone and a pure edit.
"""
    receiver = mean.expand(*target.shape[:-1], mean.shape[-1])
    return replace_coordinates(receiver, mean, basis, weights, bias, target)


def author_raw_circle_replacement(mean: t.Tensor, basis: t.Tensor,
                                  weights: t.Tensor, target: t.Tensor):
    """Literal row-vector QR formula in the paper authors' intervention code.

Reference: JoshEngels/MultiDimensionalFeatures, commit ff8c7eee8f13d78805f590ced6f3fc2227dd1daa,
intervention/circle_finding_utils.py: patch_in_subspace_activations (MIT).
This sets raw plane coordinates and mean-ablates the complement. It is not
the affine centered-coordinate constraint used in mean_ablate_coordinates.
"""
    if t.linalg.matrix_rank(weights) != weights.shape[1]:
        raise ValueError('The circular probe needs independent coordinate columns.')
    q, r = t.linalg.qr(weights, mode='reduced')
    plane = basis @ q
    return mean + target @ t.linalg.inv(r) @ plane.T - mean @ plane @ plane.T
if MAIN:


    tests.test_mean_ablation_and_literal_author_coordinates_answer_different_questions(mean_ablate_coordinates, author_raw_circle_replacement, replace_coordinates)

# %%

def capture_residual_positions(model, boundaries, encoded, positions):
    """Capture one semantic position at each supplied native residual boundary."""
    saved = {}
    handles = []

    def make_hook(index):
        def hook(module, args):
            saved[index] = (
                gather_token_positions(args[0], positions, encoded["attention_mask"])
                .detach()
                .float()
                .cpu()
            )

        return hook

    try:
        for index, boundary in enumerate(boundaries):
            handles.append(boundary.register_forward_pre_hook(make_hook(index)))
        logits = model(**encoded, use_cache=False).logits
        if set(saved) != set(range(len(boundaries))):
            raise ValueError("Not every requested residual boundary ran.")
        return logits, t.stack([saved[i] for i in range(len(boundaries))], dim=1)
    finally:
        for handle in handles:
            handle.remove()
if MAIN:


    tests.test_native_capture_preserves_baseline_and_cleans_up_on_failure(capture_residual_positions)

# %%

def positions_from_spans(offset_mapping: t.Tensor, attention_mask: t.Tensor, spans: t.Tensor):
    """Locate a whole, single-token semantic span using actual tokenizer offsets."""
    left, right = offset_mapping.unbind(-1)
    overlaps = (left < spans[:, 1, None]) & (right > spans[:, 0, None]) & attention_mask.bool()
    if not overlaps.sum(-1).eq(1).all():
        raise ValueError("Each semantic word must overlap exactly one real token.")
    positions = overlaps.long().argmax(-1)
    row = t.arange(len(spans), device=spans.device)
    if ((left[row, positions] > spans[:, 0]) | (right[row, positions] < spans[:, 1])).any():
        raise ValueError("The selected token does not contain the whole semantic word.")
    return positions


def score_calendar_logits(
    logits: t.Tensor, original_ids: t.Tensor, desired_ids: t.Tensor, calendar_ids: t.Tensor
):
    """Keep full-vocabulary correctness separate from the restricted-choice task."""
    if (
        logits.ndim != 2
        or original_ids.shape != (len(logits),)
        or desired_ids.shape != (len(logits),)
    ):
        raise ValueError("Every model row needs an original and a desired answer token.")
    if not t.isfinite(logits).all():
        raise ValueError("Nonfinite model logits cannot support an answer claim.")
    row = t.arange(len(logits), device=logits.device)
    top = logits.argmax(-1)
    restricted = calendar_ids[logits[:, calendar_ids].argmax(-1)]
    return {
        "top_token_ids": top,
        "restricted_token_ids": restricted,
        "original_full_correct": top.eq(original_ids),
        "desired_full_correct": top.eq(desired_ids),
        "original_restricted_correct": restricted.eq(original_ids),
        "desired_restricted_correct": restricted.eq(desired_ids),
        "desired_minus_original_logit": logits[row, desired_ids] - logits[row, original_ids],
    }
if MAIN:


    tests.test_token_offsets_do_not_assume_identical_prompt_lengths(positions_from_spans)
    tests.test_restricted_calendar_success_does_not_hide_full_vocabulary_failure(score_calendar_logits)

# %%

if MAIN:
    learner = SimpleNamespace(
        positions_from_spans=positions_from_spans, capture_residual_positions=capture_residual_positions,
        forward_with_residual_replacement=forward_with_residual_replacement, score_calendar_logits=score_calendar_logits,
        fit_pca=fit_pca, circular_coordinates=circular_coordinates, fit_ridge_coordinates=fit_ridge_coordinates,
        coordinate_r2=coordinate_r2, angular_predictions=angular_predictions, cyclic_permutation_test=cyclic_permutation_test,
        replace_coordinates=replace_coordinates, replace_subspace=replace_subspace, mean_ablate_coordinates=mean_ablate_coordinates,
        author_raw_circle_replacement=author_raw_circle_replacement, knn_predictions=knn_predictions,
        neighborhood_scores=neighborhood_scores, fit_procrustes=fit_procrustes,
    )
    tokenizer, model = utils.load_mistral()
    data = utils.capture_calendar_data(model, tokenizer, learner)
    for family, entry in data.items():
        sizes = {split: len(rows) for split, rows in entry.rows.items()}
        print(f"{family}: prompts {sizes}, residuals {tuple(entry.acts['final'].shape)} (prompts, block inputs, width)")
    print("example prompt:", repr(data["weekday"].rows["final"][0]["prompt"]))

# %%

if MAIN:
    rows = []
    for family, entry in data.items():
        for split in ("train", "development", "final"):
            answer = entry.choice_ids[t.tensor([row["answer"] for row in entry.rows[split]])]
            scores = score_calendar_logits(entry.logits[split], answer, answer, entry.choice_ids)
            rows.append({
                "family": family, "split": split, "prompts": len(answer),
                "calendar_accuracy": float(scores["desired_restricted_correct"].float().mean()),
                "full_vocabulary_accuracy": float(scores["desired_full_correct"].float().mean()),
            })
    display(pd.DataFrame(rows).round(3))

# %%

def intervention_success(edit_fn: Callable, pairs: SimpleNamespace, model: Callable) -> dict:
    """Edit every receiver, run the model on the edits and score the answer we asked for.

    `model(edited)` returns (calendar logits `[n, classes]`, top token ids `[n]`).
    """
    edited = edit_fn(pairs.receivers, pairs.donors)
    if edited.shape != pairs.receivers.shape:
        raise ValueError(f"the edit must keep the receivers' shape {tuple(pairs.receivers.shape)}, got shape {tuple(edited.shape)}")
    calendar_logits, top_ids = model(edited)
    rows = t.arange(len(edited))
    margin = calendar_logits[rows, pairs.desired] - calendar_logits[rows, pairs.original]
    return {
        "desired": float(calendar_logits.argmax(-1).eq(pairs.desired).float().mean()),
        "desired_full": float(top_ids.eq(pairs.calendar_ids[pairs.desired]).float().mean()),
        "margin": float(margin.mean()),
        "n": len(edited),
    }


if MAIN:
    tests.test_intervention_success(intervention_success)

# %%

if MAIN:
    learner.intervention_success = intervention_success

# %%

if MAIN:
    sweep = utils.layer_sweep(data, learner, model, tokenizer)
    utils.plot_projections(data, learner)
    utils.plot_layer_sweep(sweep)
    chosen = {family: utils.best_layer(points) for family, points in sweep.items()}
    print("layer inputs chosen by the development rule:", chosen, "| layers used below:", utils.LAYERS)

# %%

if MAIN:
    rows = []
    for family, entry in data.items():
        period, layer = len(entry.names), utils.LAYERS[family]
        point = sweep[family][layer]
        final_y = entry.labels["final"]
        # Leave one class out: fit without it, then decode the new-wordings prompts of that class.
        correct = 0
        for held_out in range(period):
            keep = entry.labels["train"].ne(held_out)
            probe = utils.fit_probe(learner, entry.acts["train"][keep, layer], entry.labels["train"][keep], period)
            rows_out = final_y.eq(held_out)
            predicted = (entry.acts["final"][rows_out, layer] - probe.mean) @ probe.basis @ probe.weights + probe.bias
            correct += int(angular_predictions(predicted, period).eq(held_out).sum())
        rows.append({
            "family": family, "layer_input": layer, "new_wording_R2": point["r2"],
            "new_wording_angle_accuracy": point["angle_accuracy"], "unseen_class_angle_accuracy": correct / len(final_y),
        })
    decoding = pd.DataFrame(rows).round(3)
    display(decoding)
    for family, points in sweep.items():
        layer = utils.LAYERS[family]
        p95 = float(np.quantile(points[layer]["order_null"], 0.95))
        stops = max(p["boundary"] for p in points if p["desired"]["full_donor"] > 0.05)
        best = utils.best_layer(points)
        print(f"{family}: lowest R² over all layers {min(p['r2'] for p in points):.2f}; order score at layer {layer} {points[layer]['order_agreement']:.2f} against a 95th percentile of {p95:.2f}; "
              f"last layer where the full donor still works on development prompts: {stops}; "
              f"paper's edit on development prompts at layer {best}: {points[best]['desired']['author_raw_mean_ablated']:.3f}, at layer {layer}: {points[layer]['desired']['author_raw_mean_ablated']:.3f}")

# %%

if MAIN:
    entry, layer = data["weekday"], utils.LAYERS["weekday"]
    probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], 7)
    pairs = utils.make_pairs(entry, layer, shift=2)
    run = utils.model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
    edits = utils.make_edits(learner, probe, pairs.donor_start, 7)
    for name in ("baseline", "pure_coordinate", "full_donor"):
        result = intervention_success(edits[name], pairs, run)
        print(f"{utils.LABELS[name]:22s} requested answer on {result['desired']:.1%} of {result['n']} prompts (whole vocabulary: {result['desired_full']:.1%})")

# %%

if MAIN:
    summary = utils.run_controls(data, learner, model, tokenizer)
    decode_rate = {row.family: row.new_wording_angle_accuracy for row in decoding.itertuples()}
    utils.plot_signature(summary, decode_rate)
    planned = summary[summary.draw.eq(-1)].set_index(["family", "condition"])
    display(planned[["n", "desired", "desired_full", "margin"]].round(3))
    null_means = summary[summary.draw.ge(0)].groupby(["family", "condition"])[["desired"]].agg(["mean", "max"]).round(3)
    display(null_means)

# %%

if MAIN:
    examples = utils.example_answers(data, learner, model, tokenizer)
    utils.plot_examples(examples, data)

# %%

if MAIN:
    x3, y3 = utils.three_clusters()
    picture = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(x3)
    size_data, gap_data = utils.cluster_stats(x3, y3)
    size_tsne, gap_tsne = utils.cluster_stats(picture, y3)
    print(f"in the data:           radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
    print(f"t-SNE (perplexity 30): radius A/B = {size_tsne:.2f}, gap(B, C) / gap(A, B) = {gap_tsne:.2f}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, points, title in zip(axes, [x3[:, :2], picture], ["The data (first two coordinates)", "t-SNE, perplexity 30"], strict=True):
        for i, name in enumerate("ABC"):
            ax.scatter(*points[y3 == i].T, s=10, label=f"cluster {name}")
        ax.set(title=title, xlabel="coordinate 1", ylabel="coordinate 2")
        ax.legend(fontsize=8)
    plt.show()

# %%

def make_tsne_lie(noise: Float[Tensor, "n d"], perplexities: tuple = (5, 30, 100), seed: int = 0) -> dict:
    """Draw noise with PCA and with t-SNE at each perplexity, and score every picture's neighbourhoods."""
    mean, basis, _ = fit_pca(noise, 2)
    pictures = {"pca": (noise - mean) @ basis}
    for perplexity in perplexities:
        tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed)
        pictures[perplexity] = t.tensor(tsne.fit_transform(noise.numpy()), dtype=t.float32)
    result = {}
    for key, picture in pictures.items():
        trust, continuity = neighborhood_scores(noise, picture, 5)
        result[key] = {"embedding": picture, "trust": trust, "continuity": continuity}
    return result


if MAIN:
    tests.test_make_tsne_lie(make_tsne_lie)

# %%

if MAIN:
    noise = t.randn(300, 50, generator=t.Generator().manual_seed(0))
    lie = make_tsne_lie(noise, (5, 30, 100))
    structured = make_tsne_lie(t.tensor(x3, dtype=t.float32), (5, 30, 100))
    random_picture = t.randn(300, 2, generator=t.Generator().manual_seed(1))
    random_trust = float(neighborhood_scores(noise, random_picture, 5)[0])
    fig = plt.figure(figsize=(16, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 4)
    for i, key in enumerate(lie):
        ax = fig.add_subplot(grid[0, i])
        ax.scatter(*lie[key]["embedding"].T, s=8, color="#37688c")
        ax.set(title=("PCA" if key == "pca" else f"t-SNE, perplexity {key}") + f"\ntrustworthiness {float(lie[key]['trust']):.2f}", xlabel="coordinate 1", ylabel="coordinate 2")
    ax = fig.add_subplot(grid[1, :])
    width = 0.35
    for offset, (label, scores, color) in enumerate([("noise (no structure)", lie, "#b64e32"), ("three clusters (structure)", structured, "#438579")]):
        ax.bar(np.arange(4) + (offset - 0.5) * width, [float(scores[key]["trust"]) for key in lie], width, label=label, color=color)
    ax.axhline(random_trust, color="black", linestyle=":", label="a random picture of the noise")
    ax.set_xticks(range(4), ["PCA"] + [f"t-SNE, perplexity {p}" for p in (5, 30, 100)])
    ax.set(ylabel="Trustworthiness (k=5)", ylim=(0, 1.3), title="The same score on the same axes: noise against structure")
    ax.legend(fontsize=9, loc="upper left")
    plt.show()
    print({str(key): (round(float(row["trust"]), 3), round(float(row["continuity"]), 3)) for key, row in lie.items()})
    print("three clusters:", {str(key): (round(float(row["trust"]), 3), round(float(row["continuity"]), 3)) for key, row in structured.items()})
    print("random picture trustworthiness:", round(random_trust, 3))

# %%

if MAIN:
    projection_records = utils.projection_sweep(data, learner)
    assert len(projection_records) == 120, "every family, control, reducer, setting and seed is kept"
    utils.plot_projection_sweep(projection_records)
    frame = pd.DataFrame(projection_records)
    umap_weekday = frame[frame.family.eq("weekday") & frame.reducer.eq("umap") & frame.control.eq("real")]
    print(f"weekday UMAP identity accuracy over 15 fits: {umap_weekday.knn_accuracy.min():.2f} to {umap_weekday.knn_accuracy.max():.2f}; aligned error over all fits: {frame.aligned_error.min():.2f} to {frame.aligned_error.max():.2f}")
    display(frame.groupby(["family", "reducer", "control"])[["knn_accuracy", "shuffled_label_accuracy", "trustworthiness", "continuity"]].mean().round(3))

# %%

if MAIN:
    projection_seed = 0
    projection_setting = 1
    utils.plot_projection_gallery(projection_records, data, seed=projection_seed, setting_index=projection_setting)

# %%

if MAIN:
    angle_records = utils.angle_play(data, learner, model, tokenizer)
    utils.plot_angle_play(angle_records)

# %%

if MAIN:
    play_family = "weekday"  # 'weekday' or 'month'
    play_start = 0  # Monday / January
    play_offset = 1
    play_shift = 2
    play_radius = 1.0
    
    entry = data[play_family]
    period, layer = len(entry.names), utils.LAYERS[play_family]
    index = next(
        i for i, row in enumerate(entry.rows["final"])
        if row["template_index"] == 0 and row["start"] == play_start and row["offset"] == play_offset
    )
    source = entry.rows["final"][index]
    probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
    receiver = entry.acts["final"][index : index + 1, layer]
    target = play_radius * circular_coordinates(t.tensor([(play_start + play_shift) % period], dtype=t.float32), period)
    changes = {
        "baseline": receiver,
        "pure_coordinate": replace_coordinates(receiver, probe.mean, probe.basis, probe.weights, probe.bias, target),
        "author_raw_mean_ablated": author_raw_circle_replacement(probe.mean, probe.basis, probe.weights, target),
        "mean_only": probe.mean[None],
    }
    run_one = utils.model_runner(model, tokenizer, learner, [source], entry.choice_ids, layer)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for ax, (condition, replacement) in zip(axes, changes.items(), strict=True):
        logits, top = run_one(replacement)
        ax.bar(range(period), logits[0].softmax(-1).numpy(), color=utils.COLORS[condition])
        ax.set_xticks(range(period), utils.SHORT[play_family], rotation=45, ha="right")
        ax.set(ylim=(0, 1.02), ylabel="Calendar-only probability", title=f"{utils.LABELS[condition]}\nTop token over the whole vocabulary: {tokenizer.decode(int(top[0]))!r}")
    desired = entry.names[(play_start + play_offset + play_shift) % period]
    fig.suptitle(f"{source['prompt']} | requested shift {play_shift:+d}, radius {play_radius:g} | desired answer: {desired}")
    plt.show()

# %%

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",  # "a" to "e" for the gain in percentage points
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",  # Include your predicted order of A, B and C at shift +3.
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

quiz = Quiz({
    "Q1": Interval("b", points=2),
    "Q2": Interval("b", points=2),
    "Q3": Interval("d", points=4),
    "Q4": Interval("e", points=3),
    "Q5": Interval("c", points=5),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    import time
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    started = time.perf_counter()
    # Q1: the exact toy model, edited to 155 degrees
    phase = t.tensor(155 * np.pi / 180, dtype=t.float64)
    toy_mean, toy_basis, _ = fit_pca(residual, 2)
    toy_z_mean, toy_weights, toy_bias = fit_ridge_coordinates((residual - toy_mean) @ toy_basis, calendar)
    toy_bias = toy_bias - toy_z_mean @ toy_weights
    toy_player = replace_coordinates(residual[:1] + 19 * rotation[:, 2], toy_mean, toy_basis, toy_weights, toy_bias, t.stack((phase.cos(), phase.sin())))
    q1_logits = calendar_logits(toy_player)[0]
    q1_value = float(q1_logits.argmax())
    print(f"Q1: at 155 degrees the exact model answers class {int(q1_value)} ({['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][int(q1_value)]}); logits {[round(float(v), 2) for v in q1_logits]}")
    # Q2: the same seven points in a different order
    q2_orders = {"every other day": [0, 2, 4, 6, 1, 3, 5], "every third day": [0, 3, 6, 2, 5, 1, 4]}
    q2_values = {name: float(cyclic_distance_agreement(calendar[order])) for name, order in q2_orders.items()}
    q2_value = q2_values["every other day"]
    print("Q2: distance agreement of the reordered ring:", {k: round(v, 3) for k, v in q2_values.items()})
    # Q3: t-SNE on noise at perplexity 2, five noise draws
    q3_trust = []
    for seed in (3, 4, 5, 6, 7):
        draw = t.randn(300, 50, generator=t.Generator().manual_seed(seed))
        q3_trust.append(float(make_tsne_lie(draw, (2,), seed=seed)[2]["trust"]))
    q3_value = float(np.median(q3_trust))
    print(f"Q3: trustworthiness at perplexity 2 over noise seeds 3 to 7: {[round(v, 3) for v in q3_trust]}; median {q3_value:.3f} (Part 5, perplexities 5, 30, 100: {[round(float(lie[p]['trust']), 3) for p in (5, 30, 100)]})")
    # Q4 and Q5: shifted pairs on Mistral
    def shifted_rates(family: str, shift: int, conditions: tuple) -> dict:
        entry, layer = data[family], utils.LAYERS[family]
        period = len(entry.names)
        probe = utils.fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
        pairs = utils.make_pairs(entry, layer, shift)
        run = utils.model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
        edits = utils.make_edits(learner, probe, pairs.donor_start, period)
        return {name: intervention_success(edits[name], pairs, run)["desired"] for name in conditions}
    
    q4_values = dict(zip("ABC", shifted_rates("weekday", 3, ("pure_coordinate", "author_raw_mean_ablated", "full_donor")).values()))
    print(
        "Q4: weekday shift +3, requested-answer share:",
        {k: round(v, 3) for k, v in q4_values.items()},
        "(shift +2 in Part 4: pure, paper's, donor =",
        [round(float(planned.loc[("weekday", c), "desired"]), 3) for c in ("pure_coordinate", "author_raw_mean_ablated", "full_donor")],
        ")",
    )
    q5_all = shifted_rates("month", 6, ("pure_coordinate", "author_raw_mean_ablated", "full_donor"))
    q5_value = q5_all["author_raw_mean_ablated"]
    print("Q5: month shift +6:", {k: round(v, 3) for k, v in q5_all.items()}, f"(the paper's plane plus mean at shift +2 in Part 4: {float(planned.loc[('month', 'author_raw_mean_ablated'), 'desired']):.3f})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs(
        q1=q1_logits.numpy(), q2={"chronological": 1.0, **q2_values}, q3={"perplexity 2 (median)": q3_value, **{f"perplexity {p}": float(lie[p]["trust"]) for p in (5, 30, 100)}},
        q4={"shift +2": [float(planned.loc[("weekday", c), "desired"]) for c in ("pure_coordinate", "author_raw_mean_ablated", "full_donor")], "shift +3": list(q4_values.values())},
        q5={"shift +2": float(planned.loc[("month", "author_raw_mean_ablated"), "desired"]), "shift +6": q5_value},
    )
    # The written key must match what these runs produced.
    lead_at_two = planned.loc[("weekday", "author_raw_mean_ablated"), "desired"] - planned.loc[("weekday", "pure_coordinate"), "desired"]
    lead_at_three = q4_values["B"] - q4_values["A"]
    q4_gain = 100 * (lead_at_two - lead_at_three)
    EDGES = {
        "Q1": [2.5, 3.5, 4.5, 5.5],
        "Q2": [-0.75, -0.25, 0.25, 0.75],
        "Q3": [0.5, 0.6, 0.7, 0.8],
        "Q4": [-15, -5, 5, 15],
        "Q5": [0.2, 0.4, 0.6, 0.8],
    }
    measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4": q4_gain, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    q4_order = Ranking.from_values(q4_values, eps=0.03).key_text
    assert q4_order == "A < B < C", f"Q4: the reveal says A < B < C, the runs say {q4_order}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%
