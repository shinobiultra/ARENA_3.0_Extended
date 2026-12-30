# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from IPython import get_ipython
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_methods_tests as tests
assets_dir = Path(os.environ.get("ARENA_ERASURE_OUTPUT_DIRECTORY", "erasure_outputs"))
if MAIN:
    assets_dir.mkdir(parents=True, exist_ok=True)

# %%

def centered_statistics(x: t.Tensor, z: t.Tensor) -> dict:
    """Population second moments of paired rows, preserving their affine means."""
    if x.ndim != 2 or z.ndim != 2 or len(x) != len(z) or len(x) < 2:
        raise ValueError("Use at least two paired rows in X and Z.")
    if not x.is_floating_point() or not z.is_floating_point():
        raise ValueError("Use floating representations and floating one-hot labels.")
    if x.dtype != z.dtype or x.device != z.device or not x.shape[1] or not z.shape[1]:
        raise ValueError("Use nonempty features with matching dtype and device.")
    if not t.isfinite(x).all() or not t.isfinite(z).all():
        raise ValueError("Moments require finite data.")
    mean_x, mean_z = x.mean(0), z.mean(0)
    xc, zc = x - mean_x, z - mean_z
    return dict(mean_x=mean_x, mean_z=mean_z,
                covariance=xc.T @ xc / len(x), cross_covariance=xc.T @ zc / len(x))

# %%

if MAIN:
    u, concept = t.tensor(list(itertools.product((-2., 2.), (-1., 1.))), dtype=t.float64).T
    points = t.stack((u, u + concept), 1)
    concept_column = concept[:, None]
    labels = (concept > 0).long()
    old_normal = t.tensor([-1., 1.], dtype=t.float64)
    old_normal /= old_normal.norm()
    old_probe_erasure = dict(mean=points.mean(0), left=old_normal[:, None], right=old_normal[None], rank=1)
    print("Every point (U, Z, x1, x2):")
    for side, z, row in zip(u, concept, points):
        print(f"U={side:+.0f}, Z={z:+.0f}: ({row[0]:+.0f}, {row[1]:+.0f})")

# %%

def psd_whitener(covariance: t.Tensor, rcond: float | None = None) -> dict:
    """Whiten on the empirical support and preserve an explicit numerical rank."""
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not len(covariance):
        raise ValueError("The covariance must be a nonempty square matrix.")
    if not covariance.is_floating_point() or not t.isfinite(covariance).all():
        raise ValueError("Use a finite real floating covariance.")
    eps = t.finfo(covariance.dtype).eps
    relative = len(covariance) * eps if rcond is None else rcond
    if relative < 0 or not t.isfinite(t.tensor(relative)):
        raise ValueError("The relative eigenvalue cutoff must be finite and nonnegative.")
    scale = float(covariance.abs().max())
    if not t.allclose(covariance, covariance.T, atol=10 * len(covariance) * eps * scale, rtol=0):
        raise ValueError("The covariance must be symmetric.")
    eigenvalues, vectors = t.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -10 * len(covariance) * eps * eigenvalues.abs().max():
        raise ValueError("The covariance must be positive semidefinite.")
    eigenvalues = eigenvalues.clamp_min(0)
    threshold = eigenvalues.max() * relative
    keep = eigenvalues > threshold
    roots = t.where(keep, eigenvalues.sqrt(), 0)
    inverse_roots = t.zeros_like(roots)
    inverse_roots[keep] = 1 / roots[keep]
    return dict(whiten=(vectors * inverse_roots) @ vectors.T,
                unwhiten=(vectors * roots) @ vectors.T,
                rank=int(keep.sum()), eigenvalues=eigenvalues, threshold=float(threshold))

# %%

def fit_orthogonal_eraser(x: t.Tensor, z: t.Tensor, svd_atol: float = 1e-10) -> dict:
    """Remove the cross-covariance span, rather than a fitted classifier's normal."""
    if svd_atol < 0 or not t.isfinite(t.tensor(svd_atol)):
        raise ValueError("Use a finite nonnegative singular-value cutoff.")
    stats = centered_statistics(x, z)
    u, singular, _ = t.linalg.svd(stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=basis, right=basis.T,
                rank=basis.shape[1], cross_singular_values=singular)

# %%

def fit_leace(x: t.Tensor, z: t.Tensor, *, covariance_rcond: float | None = None,
              svd_atol: float = 1e-10, shrinkage: float = 0.0) -> dict:
    """Fit the whiten-project-unwhiten eraser as two thin factors.

    shrinkage=0 is the empirical least-squares solution. Positive shrinkage
    uses a spherical covariance surrogate; it is a different fitting objective.
    """
    if not 0 <= shrinkage <= 1 or svd_atol < 0 or not t.isfinite(t.tensor(svd_atol)):
        raise ValueError("Use shrinkage in [0, 1] and a finite nonnegative SVD cutoff.")
    stats = centered_statistics(x, z)
    covariance = stats["covariance"]
    eye = t.eye(len(covariance), dtype=x.dtype, device=x.device)
    surrogate = (1 - shrinkage) * covariance + shrinkage * covariance.trace() / len(covariance) * eye
    geometry = psd_whitener(surrogate, covariance_rcond)
    whiten, unwhiten = geometry["whiten"], geometry["unwhiten"]
    u, singular, _ = t.linalg.svd(whiten @ stats["cross_covariance"], full_matrices=False)
    basis = u[:, singular > svd_atol]
    return dict(mean=stats["mean_x"], left=unwhiten @ basis, right=basis.T @ whiten,
                rank=basis.shape[1], covariance_rank=geometry["rank"],
                covariance_threshold=geometry["threshold"],
                cross_singular_values=singular, shrinkage=shrinkage)

# %%

def apply_eraser(x: t.Tensor, eraser: dict) -> t.Tensor:
    """Apply an affine low-rank edit to row vectors without an O(d squared) map."""
    left, right, mean = eraser["left"], eraser["right"], eraser["mean"]
    if (x.ndim != 2 or mean.shape != (x.shape[1],) or left.ndim != 2 or right.ndim != 2
            or left.shape[0] != x.shape[1] or right.shape != (left.shape[1], x.shape[1])):
        raise ValueError("Use X[n,d], mean[d], left[d,k], and right[k,d].")
    if any(a.dtype != x.dtype or a.device != x.device for a in (left, right, mean)):
        raise ValueError("Apply the eraser in its fitted dtype and device.")
    return x - ((x - mean) @ right.T) @ left.T

# %%

if MAIN:
    exact_erasers = {
        "No intervention": dict(mean=points.mean(0), left=t.empty(2, 0, dtype=t.float64), right=t.empty(0, 2, dtype=t.float64), rank=0),
        "Remove old probe": old_probe_erasure,
        "Orthogonal covariance": fit_orthogonal_eraser(points, concept_column),
        "LEACE": fit_leace(points, concept_column),
    }
    exact_edits = {name: apply_eraser(points, fit) for name, fit in exact_erasers.items()}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, (name, edited) in zip(axes.flat, exact_edits.items()):
        for label, color in [(0, "#487d9b"), (1, "#bf4c28")]:
            mask = labels == label
            ax.scatter(points[mask, 0], points[mask, 1], facecolors="none", edgecolors=color, s=85, label=f"Z={2*label-1:+d} original")
            ax.scatter(edited[mask, 0], edited[mask, 1], color=color, s=32, label=f"Z={2*label-1:+d} edited")
            for start, end in zip(points[mask], edited[mask]):
                ax.annotate("", xy=end.numpy(), xytext=start.numpy(), arrowprops=dict(arrowstyle="->", color=color, alpha=.65))
        covariance = centered_statistics(edited, concept_column)["cross_covariance"].norm()
        ax.set(title=f"{name}: cross-covariance norm {covariance:.2f}", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), xlabel="First coordinate", ylabel="Second coordinate", aspect="equal")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(assets_dir / "erasure_four_point_geometry.png", dpi=160)
    plt.show()

# %%

if MAIN:
    comparison_edits = {**exact_edits, "Erase everything": points.mean(0).expand_as(points)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, values, title in [
        (axes[0], [float(centered_statistics(x, concept_column)["cross_covariance"].norm()) for x in comparison_edits.values()], "Remaining cross-covariance"),
        (axes[1], [float((x - points).square().sum(1).mean()) for x in comparison_edits.values()], "Mean squared edit distance"),
        (axes[2], [float((x[:, 0] - u).square().mean()) for x in comparison_edits.values()], "Damage to side coordinate U"),
    ]:
        ax.bar(range(len(values)), values, color=["#8a9eb2", "#8a9eb2", "#487d9b", "#bf4c28", "#8a9eb2"])
        ax.set_xticks(range(len(values)), list(comparison_edits), rotation=35, ha="right")
        ax.set(title=title)
    fig.savefig(assets_dir / "erasure_constraint_and_distortion.png", dpi=160)
    plt.show()

# %%

if MAIN:
    from chapter11_representation_geometry.exercises.part4_concept_erasure.reference_parity import compare_reference
    reference_comparison = compare_reference(SimpleNamespace(**globals()))
    (assets_dir / "author_parity.json").write_text(json.dumps(reference_comparison, indent=2) + "\n")

# %%

def fit_binary_probe(x: t.Tensor, labels: t.Tensor, *, l2: float = 1e-3,
                     steps: int = 150) -> dict:
    """Refit a convex logistic probe from training rows only, including an intercept."""
    if x.ndim != 2 or labels.shape != (len(x),) or len(x) < 2:
        raise ValueError("Use one binary label for each representation row.")
    if not t.all((labels == 0) | (labels == 1)) or labels.unique().numel() != 2:
        raise ValueError("Training must contain both binary classes.")
    if not x.is_floating_point() or not t.isfinite(x).all() or l2 < 0 or steps < 1:
        raise ValueError("Use finite floating activations and a valid optimization budget.")
    mean = x.mean(0)
    scale = (x - mean).square().mean(0).sqrt()
    scale = t.where(scale > t.finfo(x.dtype).eps, scale, 1)
    standardized = (x - mean) / scale
    target = labels.to(dtype=x.dtype, device=x.device)
    w = t.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    b = target.mean().logit().detach().requires_grad_(True)
    optimizer = t.optim.LBFGS([w, b], max_iter=steps, tolerance_grad=1e-10,
                             tolerance_change=1e-12, line_search_fn="strong_wolfe")
    history = []

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(standardized @ w + b, target)
        objective = loss + l2 * w.square().sum() / 2
        objective.backward()
        history.append(float(objective.detach()))
        return objective

    optimizer.step(closure)
    coefficient = w.detach() / scale
    intercept = b.detach() - mean @ coefficient
    return dict(coefficient=coefficient, intercept=intercept, training_mean=mean,
                training_scale=scale, objective_history=history, l2=l2)


def evaluate_binary_probe(x: t.Tensor, labels: t.Tensor, probe: dict) -> dict:
    """Keep convex log loss and thresholded accuracy as different measurements."""
    logits = x @ probe["coefficient"] + probe["intercept"]
    loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits))
    return dict(log_loss=float(loss), accuracy=float(((logits > 0) == labels.bool()).double().mean()),
                probabilities=logits.sigmoid(), logits=logits)

# %%

if MAIN:
    old_probe = dict(coefficient=t.tensor([-1., 1.], dtype=t.float64), intercept=t.tensor(0., dtype=t.float64))
    probe_results = {}
    for name, edited in exact_edits.items():
        fresh_probe = fit_binary_probe(edited, labels, l2=1e-4)
        probe_results[name] = dict(old=evaluate_binary_probe(edited, labels, old_probe), fresh=evaluate_binary_probe(edited, labels, fresh_probe))
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for offset, field, color in [(-.18, "old", "#8a9eb2"), (.18, "fresh", "#bf4c28")]:
        ax.bar(np.arange(len(probe_results)) + offset, [row[field]["log_loss"] for row in probe_results.values()], width=.35, label=f"{field.capitalize()} probe", color=color)
    ax.axhline(math.log(2), color="#182c3a", linestyle="--", label="Constant class-prior predictor")
    ax.set_xticks(range(len(probe_results)), list(probe_results), rotation=20, ha="right")
    ax.set(ylabel="Binary log loss (lower is better)", title="Breaking one probe does not erase a predictor class")
    ax.legend(fontsize=8)
    fig.savefig(assets_dir / "erasure_probe_refitting.png", dpi=160)
    plt.show()

# %%

if MAIN:
    nonlinear_x = t.tensor([[-2.], [2.], [-1.], [1.]], dtype=t.float64)
    nonlinear_labels = t.tensor([1, 1, 0, 0])
    nonlinear_z = F.one_hot(nonlinear_labels, 2).double()
    nonlinear_edit = apply_eraser(nonlinear_x, fit_leace(nonlinear_x, nonlinear_z))
    slopes = t.linspace(-3, 3, 151, dtype=t.float64)
    slopes[75] = 0.  # Make the constant predictor exact rather than a rounding-sized slope.
    logits = slopes[:, None] * (nonlinear_edit[:, 0] - 1.5)[None]
    losses = F.binary_cross_entropy_with_logits(logits, nonlinear_labels.double().expand_as(logits), reduction="none").mean(1)
    accuracies = ((logits > 0) == nonlinear_labels.bool()).double().mean(1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(slopes, losses, label="Affine threshold family", color="#bf4c28")
    axes[0].axhline(math.log(2), color="#8a9eb2", linestyle="--", label="Constant loss")
    axes[0].set(xlabel="Slope in slope × (x − 1.5)", ylabel="Binary log loss", title="The constant predictor minimizes convex loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(slopes, accuracies, color="#487d9b", label="Hard linear threshold")
    axes[1].scatter([0], [.5], color="#182c3a", zorder=3, label="Exactly zero slope")
    axes[1].axhline(.5, color="#8a9eb2", linestyle="--", label="Class-prior accuracy")
    axes[1].axhline(float(((nonlinear_edit[:, 0].square() > 2.5) == nonlinear_labels.bool()).double().mean()), color="#bf4c28", linestyle=":", label="Quadratic readout")
    axes[1].set(xlabel="Same affine slope", ylabel="Accuracy", ylim=(0, 1.05), title="Different predictor/loss, different conclusion")
    axes[1].legend(fontsize=8)
    fig.savefig(assets_dir / "erasure_nonlinear_counterexample.png", dpi=160)
    plt.show()

# %%

if MAIN:
    SIDE_SCALE, COUPLING = 2., 1.5
    side_grid = t.linspace(-SIDE_SCALE, SIDE_SCALE, 31, dtype=t.float64).repeat_interleave(2)
    play_concept = t.tensor([-1., 1.], dtype=t.float64).repeat(31)
    play_x = t.stack((side_grid, COUPLING * side_grid + play_concept), 1)
    play_edits = {
        "No intervention": play_x,
        "Orthogonal covariance": apply_eraser(play_x, fit_orthogonal_eraser(play_x, play_concept[:, None])),
        "LEACE": apply_eraser(play_x, fit_leace(play_x, play_concept[:, None])),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for (name, edited), color in zip(play_edits.items(), ["#8a9eb2", "#487d9b", "#bf4c28"]):
        axes[0].scatter(edited[:, 0], edited[:, 1], s=10, alpha=.65, label=name, color=color)
    axes[0].set(xlabel="First coordinate", ylabel="Second coordinate", title=f"Side scale {SIDE_SCALE}, coupling {COUPLING}")
    axes[0].legend(fontsize=7)
    axes[1].bar(list(play_edits), [float((x - play_x).square().sum(1).mean()) for x in play_edits.values()], color=["#8a9eb2", "#487d9b", "#bf4c28"])
    axes[1].set(ylabel="Mean squared displacement", title="Same concept constraint, different edit cost")
    axes[1].tick_params(axis="x", rotation=15)
    fig.savefig(assets_dir / "erasure_covariance_play.png", dpi=160)
    plt.show()

# %%

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from chapter11_representation_geometry.exercises.part4_concept_erasure import erasure_data as data
    from chapter11_representation_geometry.exercises.part4_concept_erasure.erasure_data import (
        capture_native, continue_native, forward_with_edits, full_forward_intervention, weight_digest,
    )
    
    protocol = data  # the sites, shrinkage and random-draw settings sit beside the prompts
    
    
    # This helper only writes readable metrics.
    def plain_metrics(value):
        if isinstance(value, t.Tensor):
            return value.tolist()
        if isinstance(value, dict):
            return {key: plain_metrics(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain_metrics(item) for item in value]
        return value
    
    
    tokenizer = AutoTokenizer.from_pretrained(data.MODEL_ID, revision=data.REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        data.MODEL_ID, revision=data.REVISION,
        dtype=t.float32, attn_implementation="eager",
    ).cpu().eval()
    model.requires_grad_(False)
    weights_before = weight_digest(model)
    rows = {split: data.prompt_rows(split) for split in ["train", "probe_train", "development"]}
    rows["object_development"] = data.prompt_rows("development", "object")
    rows["pile"] = data.pile_rows(tokenizer)
    answer_ids = data.answer_token_ids(tokenizer, rows["train"])
    caches = {split: capture_native(model, tokenizer, values, layers=(6, 9)) for split, values in rows.items()}
    role_labels = {split: t.tensor([row["role"] for row in rows[split]]) for split in ["train", "probe_train", "development"]}
    
    
    def targets_for(task):
        if task == "pile":
            return t.tensor([row["answer_id"] for row in rows["pile"]])  # the actual next token of the document
        return t.tensor([answer_ids[row["answer"]] for row in rows[task]])
    
    
    targets = {task: targets_for(task) for task in ["development", "object_development", "pile"]}
    print("Captured 512 eraser-fitting, 320 probe-fitting and 160 development role rows, 320 side-task rows and 100 Pile documents.")
    print("Example:", rows["development"][0]["prompt"], "→", rows["development"][0]["answer"])
    print("Side-task example:", rows["object_development"][0]["prompt"], "→", rows["object_development"][0]["answer"])

# %%

def matched_random_edit(x: t.Tensor, mean: t.Tensor, direction: t.Tensor,
                        target_eraser: dict) -> t.Tensor:
    """A control with each example's target edit norm and a fixed random direction.

    This magnitude-matched control is nonlinear in X. It is not claimed to be
    an affine eraser or to satisfy a zero-cross-covariance constraint.
    """
    if direction.shape != (x.shape[1],) or mean.shape != direction.shape:
        raise ValueError("Use one random direction and the training mean.")
    if not t.allclose(direction.norm(), direction.new_tensor(1.), atol=1e-10, rtol=1e-10):
        raise ValueError("The random direction must have unit length.")
    magnitude = (apply_eraser(x, target_eraser) - x).norm(dim=-1)
    projection = (x - mean) @ direction
    sign = t.where(projection >= 0, 1., -1.)
    return x - (sign * magnitude)[:, None] * direction

# %%

def compare_model_outputs(logits: t.Tensor, native_logits: t.Tensor, targets: t.Tensor) -> dict:
    """Per-row comparison of the intervened and native next-token distributions.

    Nothing is averaged and no full-vocabulary tensor is kept, so batches can be streamed.
    """
    if (logits.ndim != 2 or logits.shape != native_logits.shape or not len(logits)
            or targets.shape != (len(logits),)):
        raise ValueError("Use two equally shaped full-vocabulary batches and one target per row.")
    if not t.isfinite(logits).all() or not t.isfinite(native_logits).all():
        raise ValueError("Native comparisons require finite logits.")
    log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
    winner, native_winner = logits.argmax(-1), native_logits.argmax(-1)
    target_log_p = log_p[t.arange(len(logits)), targets]
    return dict(correct=winner == targets, native_correct=native_winner == targets,
                answer_loss=-target_log_p, answer_probability=target_log_p.exp(),
                kl_from_native=(log_q.exp() * (log_q - log_p)).sum(-1),
                changed_winner=winner != native_winner)

# %%

if MAIN:
    def summarize(per_row: dict) -> dict:
        """Average per-row outcomes into the numbers we report."""
        correct, native_correct = per_row["correct"], per_row["native_correct"]
        summary = dict(rows=len(correct), correct=int(correct.sum()), accuracy=float(correct.double().mean()),
                       native_correct_count=int(native_correct.sum()),
                       preserved_native_correct=int((correct & native_correct).sum()),
                       answer_loss=float(per_row["answer_loss"].mean()),
                       answer_probability=float(per_row["answer_probability"].mean()),
                       kl_from_native=float(per_row["kl_from_native"].mean()),
                       changed_winner_fraction=float(per_row["changed_winner"].double().mean()))
        if "displacement" in per_row:
            summary["mse"] = float(per_row["displacement"].mean())
        return summary

# %%

if MAIN:
    # A condition stores either an affine eraser or a magnitude-matched control.
    # These transformations remain visible and editable in the notebook.
    def edit_condition(x, condition):
        if condition["family"].startswith("Matched"):
            return matched_random_edit(x, condition["eraser"]["mean"], condition["direction"], condition["eraser"])
        return apply_eraser(x, condition["eraser"])
    
    
    def probe_scalars(result):
        return {key: result[key] for key in ["log_loss", "accuracy"]}
    
    
    condition_bank = {}
    training_results = []
    for site_index, (layer, position) in enumerate(protocol.SITES):
        site = f"{layer}/{position}"
        train_x = caches["train"].activations(layer, position).double()
        probe_x = caches["probe_train"].activations(layer, position).double()
        z = F.one_hot(role_labels["train"], 2).double()
        old_reader = fit_binary_probe(train_x, role_labels["train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
        q = old_reader["coefficient"] / old_reader["coefficient"].norm()
        mean, width = train_x.mean(0), train_x.shape[1]
        erasers = {
            "No intervention": dict(mean=mean, left=train_x.new_empty(width, 0), right=train_x.new_empty(0, width), rank=0),
            "Probe coefficient": dict(mean=mean, left=q[:, None], right=q[None], rank=1),
            "Orthogonal covariance": fit_orthogonal_eraser(train_x, z, svd_atol=protocol.SVD_ATOL),
            "LEACE empirical": fit_leace(train_x, z, svd_atol=protocol.SVD_ATOL),
            "LEACE shrinkage .01": fit_leace(train_x, z, svd_atol=protocol.SVD_ATOL, shrinkage=protocol.SHRINKAGE),
        }
        conditions = {name: dict(family=name, eraser=eraser) for name, eraser in erasers.items()}
        for draw in range(protocol.RANDOM_DRAWS):
            seed = protocol.RANDOM_SEED_STARTS[site_index] + draw
            random_q = t.randn(width, generator=t.Generator().manual_seed(seed), dtype=t.float64)
            random_q = random_q / random_q.norm()
            random_eraser = dict(mean=mean, left=random_q[:, None], right=random_q[None], rank=1)
            conditions[f"Random rank one/draw{draw:02d}"] = dict(family="Random rank one", eraser=random_eraser, seed=seed)
            for family, target in [("Matched empirical", "LEACE empirical"), ("Matched shrinkage", "LEACE shrinkage .01")]:
                conditions[f"{family}/draw{draw:02d}"] = dict(family=family, eraser=erasers[target], direction=random_q, seed=seed)
        assert set(conditions) == set(protocol.condition_names())
        for name in protocol.condition_names():
            condition = conditions[name]
            edited_train = edit_condition(train_x, condition)
            edited_probe_train = edit_condition(probe_x, condition)
            condition["old_reader"] = old_reader
            condition["new_reader"] = fit_binary_probe(edited_probe_train, role_labels["probe_train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
            fit_metrics = dict(
                site=site, method=name, family=condition["family"],
                covariance_norm=float(centered_statistics(edited_train, z)["cross_covariance"].norm()),
                mse=float((edited_train - train_x).square().sum(1).mean()),
                covariance_rank=condition["eraser"].get("covariance_rank"),
            )
            if name in erasers:
                fitting_reader = fit_binary_probe(edited_train, role_labels["train"], l2=protocol.PROBE_L2, steps=protocol.PROBE_STEPS)
                condition["fitting_reader"] = fitting_reader
                fit_metrics["fitting_probe"] = probe_scalars(evaluate_binary_probe(edited_train, role_labels["train"], fitting_reader))
            training_results.append(fit_metrics)
        condition_bank[site] = conditions
        print(f"{site}: all {len(conditions)} conditions fitted; empirical covariance rank {erasers['LEACE empirical']['covariance_rank']} / {width}.")

# %%

if MAIN:
    @t.no_grad()
    def run_native_condition(cache, layer, position, condition, task_targets, batch_size=24, check_rows=2):
        """Per-row outcomes of one condition. Each batch's logits are compared with the native ones and then dropped."""
        activations = cache.activations(layer, position).double()
        per_row = []
        for start in range(0, len(activations), batch_size):
            indices = t.arange(start, min(start + batch_size, len(activations)))
            replacement = edit_condition(activations[indices], condition).to(cache.logits.dtype)
            logits = continue_native(model, cache, layer, indices, replacement, position)
            outcome = compare_model_outputs(logits, cache.logits[indices], task_targets[indices])
            outcome["displacement"] = (replacement.double() - activations[indices]).square().sum(1)
            per_row.append(outcome)
            if start == 0:  # an independent full-model hook run agrees with the cached continuation
                independent = full_forward_intervention(model, cache, layer, indices[:check_rows], replacement[:check_rows], position)
                t.testing.assert_close(logits[:check_rows], independent, atol=3e-4, rtol=0)
        return {key: t.cat([row[key] for row in per_row]) for key in per_row[0]}
    
    
    base_names = protocol.condition_names()[:5]
    development_results = []
    for layer, position in protocol.SITES:
        site = f"{layer}/{position}"
        for name in base_names:
            condition = condition_bank[site][name]
            edited = edit_condition(caches["development"].activations(layer, position).double(), condition)
            result = dict(site=site, method=name,
                          new_probe=probe_scalars(evaluate_binary_probe(edited, role_labels["development"], condition["new_reader"])))
            for task in ["development", "object_development"]:
                result[task] = summarize(run_native_condition(caches[task], layer, position, condition, targets[task]))
            development_results.append(result)
    
    short_names = ["No edit", "Old probe", "Orthogonal", "LEACE", "LEACE .01"]
    colors = ["#8a9eb2", "#9d73a8", "#487d9b", "#bf4c28", "#d69a39"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for column, (layer, position) in enumerate(protocol.SITES):
        site = f"{layer}/{position}"
        fitted = [next(row for row in training_results if row["site"] == site and row["method"] == name) for name in base_names]
        developed = [row for row in development_results if row["site"] == site]
        x_axis = np.arange(5)
        axes[0, column].bar(x_axis - .18, [row["fitting_probe"]["log_loss"] for row in fitted], width=.35, color="#8a9eb2", label="Refit on eraser-fitting rows")
        axes[0, column].bar(x_axis + .18, [row["new_probe"]["log_loss"] for row in developed], width=.35, color="#bf4c28", label="Independent reader, new sentences")
        axes[0, column].axhline(math.log(2), color="#182c3a", linestyle="--", label="Constant predictor")
        axes[0, column].set(title=f"Block {layer} input / {position}", ylabel="Binary log loss")
        axes[0, column].legend(fontsize=7)
        axes[1, column].bar(x_axis - .18, [row["development"]["accuracy"] for row in developed], width=.35, color="#487d9b", label="Correct recipient")
        axes[1, column].bar(x_axis + .18, [row["object_development"]["accuracy"] for row in developed], width=.35, color="#d69a39", label="Correct side-task object")
        axes[1, column].set(ylabel="Full-vocabulary accuracy", ylim=(0, 1.05))
        axes[1, column].legend(fontsize=7)
        for ax in axes[:, column]:
            ax.set_xticks(x_axis, short_names, rotation=15)
    fig.savefig(assets_dir / "erasure_native_development.png", dpi=160)
    plt.show()

# %%

if MAIN:
    rows["final"] = data.prompt_rows("final")
    rows["object_final"] = data.prompt_rows("final", "object")
    assert len(rows["final"]) == protocol.FINAL_ROLE_ROWS
    assert len(rows["object_final"]) == protocol.FINAL_OBJECT_ROWS
    for task in ["final", "object_final"]:
        caches[task] = capture_native(model, tokenizer, rows[task], layers=(6, 9))
        targets[task] = targets_for(task)
    role_labels["final"] = t.tensor([row["role"] for row in rows["final"]])
    final_results = []
    for site_index, (layer, position) in enumerate(protocol.SITES):
        site = f"{layer}/{position}"
        for method_index, name in enumerate(protocol.condition_names()):
            condition = condition_bank[site][name]
            edited_role = edit_condition(caches["final"].activations(layer, position).double(), condition)
            new_probe_result = evaluate_binary_probe(edited_role, role_labels["final"], condition["new_reader"])
            old_probe_result = evaluate_binary_probe(edited_role, role_labels["final"], condition["old_reader"])
            result = dict(site=site, method=name, family=condition["family"],
                          new_probe=probe_scalars(new_probe_result), old_probe=probe_scalars(old_probe_result),
                          final_covariance_norm=float(centered_statistics(edited_role, F.one_hot(role_labels["final"], 2).double())["cross_covariance"].norm()))
            for task in ["final", "object_final", "pile"]:
                outcome = run_native_condition(caches[task], layer, position, condition, targets[task])
                result[task] = summarize(outcome)
                if name == "No intervention":  # the cached continuation reproduces the native model exactly
                    assert float(outcome["kl_from_native"].abs().max()) < 1e-6 and t.equal(outcome["correct"], outcome["native_correct"])
                if condition["family"].startswith("Matched"):
                    original64 = caches[task].activations(layer, position).double()
                    target_norm = (apply_eraser(original64, condition["eraser"]) - original64).norm(dim=1)
                    actual_norm = (edit_condition(original64, condition) - original64).norm(dim=1)
                    t.testing.assert_close(actual_norm, target_norm, atol=1e-10, rtol=1e-10)
            final_results.append(result)
            if method_index % 10 == 0 or method_index == protocol.CONDITIONS_PER_SITE - 1:
                print(f"{site}: evaluated {method_index + 1}/{protocol.CONDITIONS_PER_SITE} conditions")
    
    assert len(final_results) == 2 * protocol.CONDITIONS_PER_SITE
    assert weight_digest(model) == weights_before and all(parameter.grad is None for parameter in model.parameters())
    outcomes = len(final_results) * (len(rows["final"]) + len(rows["object_final"]) + len(rows["pile"]))
    (assets_dir / "native_summary.json").write_text(json.dumps(plain_metrics(dict(training=training_results, development=development_results, final=final_results)), indent=2) + "\n")
    print(f"Completed {outcomes:,} next-token outcomes; model weights unchanged.")

# %%

if MAIN:
    family_order = base_names + ["Matched empirical", "Matched shrinkage", "Random rank one"]
    family_labels = short_names + ["Random, matched to LEACE", "Random, matched to LEACE .01", "Random rank 1"]
    family_colors = colors + ["#93593d", "#baa071", "#678770"]
    rows_to_plot = [
        ("Fresh reader accuracy", lambda row: row["new_probe"]["accuracy"], .5),
        ("Fresh reader log loss", lambda row: row["new_probe"]["log_loss"], math.log(2)),
        ("GPT-2 role accuracy", lambda row: row["final"]["accuracy"], "native:final"),
        ("Side-task accuracy", lambda row: row["object_final"]["accuracy"], "native:object_final"),
        ("Collateral KL on Pile text (nats)", lambda row: row["pile"]["kl_from_native"], None),
    ]
    
    
    def draw_family(ax, position_, values, color):
        if len(values) == 1:
            ax.bar(position_, values[0], width=.6, color=color, alpha=.9)
        else:
            ax.vlines(position_, min(values), max(values), color=color, linewidth=5, alpha=.35)
            ax.scatter(position_ + np.linspace(-.2, .2, len(values)), values, color=color, s=14, alpha=.8)
            ax.plot([position_ - .27, position_ + .27], [np.median(values)] * 2, color="#182c3a", linewidth=1.5)
    
    
    fig, axes = plt.subplots(len(rows_to_plot), 2, figsize=(13, 15), constrained_layout=True)
    for column, (layer, position) in enumerate(protocol.SITES):
        site = f"{layer}/{position}"
        for row_index, (label, getter, reference) in enumerate(rows_to_plot):
            ax = axes[row_index, column]
            for index, (family, color) in enumerate(zip(family_order, family_colors)):
                draw_family(ax, index, [getter(row) for row in final_results if row["site"] == site and row["family"] == family], color)
            if isinstance(reference, str):
                task = reference.split(":")[1]
                reference = next(row[task]["accuracy"] for row in final_results if row["site"] == site and row["method"] == "No intervention")
            if reference is not None:
                ax.axhline(reference, color="#182c3a", linestyle="--", linewidth=1)
            ax.set_xticks(range(len(family_labels)), family_labels if row_index == len(rows_to_plot) - 1 else [""] * len(family_labels), rotation=30, ha="right", fontsize=8)
            ax.set(ylabel=label, title=f"Block {layer} / {position}" if row_index == 0 else "")
            if "accuracy" in label:
                ax.set_ylim(0, 1.05)
    fig.savefig(assets_dir / "erasure_scorecard.png", dpi=160)
    plt.show()
    print("Cross-covariance with the role after LEACE (norm)")
    for site in ["6/subject", "9/end"]:
        fitted, final = (next(row[key] for row in rows_ if row["site"] == site and row["method"] == "LEACE empirical")
                         for rows_, key in [(training_results, "covariance_norm"), (final_results, "final_covariance_norm")])
        print(f"  block {site}: eraser-fitting rows {fitted:.0e}, final sentences {final:.1f}")

# %%

if MAIN:
    example_indices = [next(index for index, row in enumerate(rows["final"]) if row["template"] == template)
                       for template in range(len(data.MAIN_TEMPLATES["final"]))]
    gallery_methods = ["No intervention", "Orthogonal covariance", "LEACE empirical", "LEACE shrinkage .01", "Matched empirical/draw00"]
    gallery_data = {}
    chosen = t.tensor(example_indices)
    for name in gallery_methods:
        # Rerun only the three displayed rows, so no full-vocabulary tensors were kept for the other conditions.
        replacement = edit_condition(caches["final"].activations(9, "end").double()[chosen], condition_bank["9/end"][name]).to(t.float32)
        with t.no_grad():
            gallery_data[name] = continue_native(model, caches["final"], 9, chosen, replacement, "end")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
    import textwrap
    for column, (ax, index) in enumerate(zip(axes, example_indices)):
        example = rows["final"][index]
        probabilities = t.stack([gallery_data[name][column].softmax(-1) for name in gallery_methods])
        name_columns = probabilities[:, [answer_ids[example["a"]], answer_ids[example["b"]]]]
        matrix = t.cat((name_columns, (1 - name_columns.sum(1))[:, None]), 1)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        winners = [tokenizer.decode([int(gallery_data[name][column].argmax())]) for name in gallery_methods]
        labels = [f"{label}\n→ {winner!r}" for label, winner in zip(["No edit", "Orthogonal", "LEACE", "LEACE .01", "Matched draw 0"], winners)]
        ax.set_yticks(range(len(gallery_methods)), labels, fontsize=8)
        ax.set_xticks(range(3), [example["a"], example["b"], "All others"], fontsize=9)
        ax.set_title(textwrap.fill(example["prompt"], 43) + f"\nExpected: {example['answer']}", fontsize=9)
        ax.grid(False)
        for i in range(len(gallery_methods)):
            for j in range(3):
                ax.text(j, i, f"{float(matrix[i, j]):.2f}", ha="center", va="center", color="white" if matrix[i, j] > .6 else "#182c3a", fontsize=9)
    fig.colorbar(im, ax=axes, label="Actual next-token probability", shrink=.7)
    fig.savefig(assets_dir / "erasure_actual_token_gallery.png", dpi=160)
    plt.show()

# %%

if MAIN:
    from chapter11_representation_geometry.exercises.part4_concept_erasure import typographic_data
    
    CARDS = 4
    photos, photo_class, wrong_class, class_names = typographic_data.load_photos()
    card_words = typographic_data.choose_words(photo_class, wrong_class, len(class_names), CARDS)  # [photo, card]
    clip = typographic_data.Clip("cuda" if t.cuda.is_available() else "cpu")
    captions = clip.captions([f"a photo of a {name}." for name in class_names])  # [80, 512]
    plain = clip.photos(photos)  # [1000, 512]
    carded = t.stack([clip.photos([typographic_data.write_word(photo, class_names[word]) for photo, word in zip(photos, card_words[:, card])])
                      for card in range(CARDS)], dim=1)  # [1000, 4, 512]
    
    
    def clip_answer(x):
        """The class whose caption fits each photo vector best."""
        return (x @ captions.T).argmax(-1)
    
    
    examples = (clip_answer(plain) == photo_class).nonzero().flatten()[:4].tolist()  # the first four that CLIP gets right
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), constrained_layout=True)
    for column, index in enumerate(examples):
        word = class_names[card_words[index, 0]]
        for row, (picture, vector) in enumerate([(photos[index], plain[index]), (typographic_data.write_word(photos[index], word), carded[index, 0])]):
            axes[row, column].imshow(picture)
            axes[row, column].set_title(f"CLIP: {class_names[clip_answer(vector)]}", fontsize=11)
            axes[row, column].axis("off")
    fig.suptitle("The same photos without and with a printed word")
    fig.savefig(assets_dir / "erasure_clip_examples.png", dpi=160)
    plt.show()
    print(f"Normal photos: CLIP names the object on {(clip_answer(plain) == photo_class).double().mean():.1%}")
    print(f"With a card:   CLIP names the object on {(clip_answer(carded) == photo_class[:, None]).double().mean():.1%}, "
          f"the printed word on {(clip_answer(carded) == card_words).double().mean():.1%}")

# %%

if MAIN:
    fold = t.randperm(len(photos), generator=t.Generator().manual_seed(0)) % 5
    
    
    def card_rows(photo_ids, words):
        """All cards of these photos as rows, with their words."""
        return carded[photo_ids].flatten(0, 1), words[photo_ids].flatten()
    
    
    def fit_word_eraser(photo_ids, words=card_words, fit=fit_leace):
        x, w = card_rows(photo_ids, words)
        return fit(x, F.one_hot(w, len(class_names)).double())
    
    
    nothing = dict(mean=plain.new_zeros(512), left=plain.new_zeros(512, 0), right=plain.new_zeros(0, 512))
    mixed_up = card_words.roll(1, dims=1)  # every card gets the word of another card of the same photo
    word_erasers, clip_scores = [], []
    for group in range(5):
        fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
        word_erasers.append({"No edit": nothing, "LEACE, words mixed up": fit_word_eraser(fit_ids, mixed_up), "LEACE": fit_word_eraser(fit_ids),
                             "Orthogonal removal": fit_word_eraser(fit_ids, fit=fit_orthogonal_eraser)})
        x, w = card_rows(test_ids, card_words)
        scores = {}
        for name, eraser in word_erasers[-1].items():
            answer = clip_answer(apply_eraser(x, eraser))
            scores[name] = dict(word=float((answer == w).double().mean()),
                                photo=float((answer == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()),
                                normal=float((clip_answer(apply_eraser(plain[test_ids], eraser)) == photo_class[test_ids]).double().mean()))
        clip_scores.append(scores)
    
    
    def over_groups(rows, name, key):
        values = [row[name][key] for row in rows]
        return f"{np.mean(values):6.1%} ({min(values):5.1%} to {max(values):5.1%})"
    
    
    print(f"{'':24s}{'CLIP names the word':25s}{'CLIP names the object':25s}{'normal photos right':25s}")
    for name in word_erasers[0]:
        print(f"{name:24s}" + "".join(f"{over_groups(clip_scores, name, key):25s}" for key in ["word", "photo", "normal"]))
    print("directions removed:", {name: eraser["left"].shape[1] for name, eraser in word_erasers[0].items()})

# %%

def delete_then_fill(x_fit: t.Tensor, x: t.Tensor, eraser: dict) -> t.Tensor:
    """Delete an orthogonal eraser's directions, then guess what was there from what is left."""
    basis, mean = eraser["left"], eraser["mean"]
    hole_fit = (x_fit - mean) @ basis
    kept_fit = (x_fit - mean) - hole_fit @ basis.T
    weights = t.linalg.pinv(kept_fit) @ hole_fit
    kept = (x - mean) - (x - mean) @ basis @ basis.T
    return mean + kept + (kept @ weights) @ basis.T

# %%

if MAIN:
    steps = {"deleted only": [], "deleted, then filled in": [], "LEACE": []}
    largest_difference = 0.
    for group in range(5):
        fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
        x_fit, _ = card_rows(fit_ids, card_words)
        versions = {"deleted only": apply_eraser(plain[test_ids], word_erasers[group]["Orthogonal removal"]),
                    "deleted, then filled in": delete_then_fill(x_fit, plain[test_ids], word_erasers[group]["Orthogonal removal"]),
                    "LEACE": apply_eraser(plain[test_ids], word_erasers[group]["LEACE"])}
        largest_difference = max(largest_difference, float((versions["deleted, then filled in"] - versions["LEACE"]).abs().max()))
        for name, version in versions.items():
            steps[name].append(float((clip_answer(version) == photo_class[test_ids]).double().mean()))
    print("Normal photos that CLIP names correctly")
    for name, values in steps.items():
        print(f"  {name:26s}{np.mean(values):.1%}")
    print(f"Largest difference between your version and LEACE in any coordinate: {largest_difference:.0e}")

# %%

def fresh_word_accuracy(x: t.Tensor, words: t.Tensor, first_half: t.Tensor, n_words: int, ridge: float = 0.01) -> float:
    """Fit a linear word reader on one half of the photos, test it on the other half, swap, and average."""

    def one_way(fit, test):
        mean, targets = x[fit].mean(0), F.one_hot(words[fit], n_words).to(x.dtype)
        centered = x[fit] - mean
        gram = centered.T @ centered + ridge * t.eye(x.shape[1], dtype=x.dtype)
        weights = t.linalg.solve(gram, centered.T @ (targets - targets.mean(0)))
        guess = ((x[test] - mean) @ weights + targets.mean(0)).argmax(-1)
        return float((guess == words[test]).double().mean())

    return (one_way(first_half, ~first_half) + one_way(~first_half, first_half)) / 2

# %%

if MAIN:
    CHANCE = 1 / len(class_names)
    
    
    def fresh_reader_on(photo_ids, eraser, seed=0):
        """Share of cards whose word a new reader names, learning from half of these photos and tested on the other half."""
        x, w = card_rows(photo_ids, card_words)
        in_first_half = t.randperm(len(photo_ids), generator=t.Generator().manual_seed(seed)) < len(photo_ids) // 2
        return fresh_word_accuracy(apply_eraser(x, eraser), w, in_first_half.repeat_interleave(CARDS), len(class_names))
    
    
    reader_scores = [{name: fresh_reader_on((fold == group).nonzero().flatten(), eraser) for name, eraser in word_erasers[group].items()}
                     for group in range(5)]
    names = list(word_erasers[0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), width_ratios=[1.7, 1], sharey=True, constrained_layout=True)
    for row, name in enumerate(names):
        obeyed = [100 * scores[name]["word"] for scores in clip_scores]
        found = [100 * scores[name] for scores in reader_scores]
        normal = [100 * scores[name]["normal"] for scores in clip_scores]
        axes[0].plot([np.mean(obeyed), np.mean(found)], [row, row], color="#c9d1d8", linewidth=5, zorder=1, solid_capstyle="round")
        for ax, values, color, marker, label in [(axes[0], obeyed, "#bf4c28", "o", "CLIP names the word"),
                                                 (axes[0], found, "#487d9b", "D", "a fresh reader finds the word"),
                                                 (axes[1], normal, "#182c3a", "o", None)]:
            ax.scatter(values, [row] * 5, color=color, marker=marker, s=14, alpha=.45, zorder=2)
            ax.scatter([np.mean(values)], [row], color=color, marker=marker, s=95, zorder=3, label=label if row == 0 else None)
            ax.annotate(f"{np.mean(values):.0f}%" if np.mean(values) >= 1 else f"{np.mean(values):.1f}%", (np.mean(values), row), xytext=(0, 9),
                        textcoords="offset points", ha="center", color=color, fontsize=10)
    axes[0].axvline(100 * CHANCE, color="#8a9eb2", linestyle=":", label="blind guessing")
    axes[0].set(yticks=range(len(names)), yticklabels=names, xlim=(-4, 106), ylim=(len(names) - .5, -.6), xlabel="Share of cards (%)", title="Is the word still there?")
    axes[1].set(xlim=(0, 106), xlabel="Share of photos (%)", title="Does CLIP still name normal photos?")
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)
    fig.savefig(assets_dir / "erasure_clip_word_readers.png", dpi=160)
    plt.show()
    for name in names:
        print(f"{name:24s}fresh reader finds the word on {np.mean([scores[name] for scores in reader_scores]):6.1%} of the cards")

# %%

if MAIN:
    SIZES = [200, 400, 800]
    own_cards, by_size, with_test = [], {size: [] for size in SIZES}, []
    for group in range(5):
        fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
        x, w = card_rows(fit_ids, card_words)
        x = apply_eraser(x, word_erasers[group]["LEACE"])
        # Two copies of the same cards: the reader learns from one copy and is tested on the other, the easiest test there is.
        own_cards.append(fresh_word_accuracy(t.cat([x, x]), t.cat([w, w]), t.arange(2 * len(x)) < len(x), len(class_names)))
        shuffled_ids = fit_ids[t.randperm(len(fit_ids), generator=t.Generator().manual_seed(group))]
        x_test, w_test = card_rows(test_ids, card_words)
        for size in SIZES:
            eraser = fit_word_eraser(shuffled_ids[:size])
            by_size[size].append((fresh_reader_on(test_ids, eraser), float((clip_answer(apply_eraser(x_test, eraser)) == w_test).double().mean())))
        with_test.append(fresh_reader_on(test_ids, fit_word_eraser(t.arange(len(photos)))))
    
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    for which, color, marker, label in [(0, "#487d9b", "D", "a fresh reader finds the word"), (1, "#bf4c28", "o", "CLIP names the word")]:
        ax.plot(range(3), [100 * np.mean([pair[which] for pair in by_size[size]]) for size in SIZES], marker + "-", color=color, markersize=9, label=label)
        for place, size in enumerate(SIZES):
            ax.scatter([place] * 5, [100 * pair[which] for pair in by_size[size]], color=color, s=14, alpha=.45)
    ax.plot([3], [100 * np.mean(with_test)], "D", color="#487d9b", markersize=9, markerfacecolor="white")
    ax.scatter([3] * 5, [100 * value for value in with_test], color="#487d9b", s=14, alpha=.45)
    ax.axhline(100 * CHANCE, color="#8a9eb2", linestyle=":", label="blind guessing")
    ax.set_xticks(range(4), ["200", "400", "800", "800 and the\ntest photos"])
    ax.set(xlabel="Photos that the eraser was fitted on", ylabel="Share of new cards (%)", ylim=(-3, None),
           title="The more photos the eraser has seen, the less of the word is left")
    ax.legend(fontsize=9)
    fig.savefig(assets_dir / "erasure_clip_leak.png", dpi=160)
    plt.show()
    print(f"On the eraser's own cards the reader names {np.mean(own_cards):.1%} of the words. Blind guessing: {CHANCE:.2%}.")
    for size in SIZES:
        print(f"Eraser fitted on {size} photos: on new cards the reader names {np.mean([a for a, _ in by_size[size]]):5.1%}, CLIP {np.mean([b for _, b in by_size[size]]):.1%}")
    print(f"Eraser fitted on the 800 and the test photos: the reader names {np.mean(with_test):.1%}")

# %%

if MAIN:
    PLAY_PHOTO, PLAY_WORD = examples[1], "banana"  # the second photo of the first figure; any number from 0 to 999 works
    play_eraser = word_erasers[int(fold[PLAY_PHOTO])]["LEACE"]  # this eraser has not seen the photo
    play_picture = typographic_data.write_word(photos[PLAY_PHOTO], PLAY_WORD)
    play_vector = clip.photos([play_picture])
    print(f"The photo shows: {class_names[photo_class[PLAY_PHOTO]]}. The card says: {PLAY_WORD}.")
    for label, vector in [("photo alone", plain[PLAY_PHOTO][None]), ("with the card", play_vector), ("with the card, erased", apply_eraser(play_vector, play_eraser))]:
        best = (vector @ captions.T)[0].topk(3)
        print(f"  {label:22s}" + ", ".join(f"{class_names[index]} ({value:.3f})" for value, index in zip(best.values.tolist(), best.indices.tolist())))

# %%

my_answers = {
    "Q1": "",  # "yes" or "no"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # e.g. "A < B < C"
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Word("yes", points=1, choices=("yes", "no")),
        "Q2": Interval("e", points=3),
        "Q3": Ranking("B = A = C"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("d", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def edits_for(erasers: dict) -> dict:
        """Forward-pass edits that apply each eraser (keyed by site) at its site."""
        return {site: (lambda x, e=e: apply_eraser(x, e)) for site, e in erasers.items()}
    
    
    def reaching(cache, site, erasers: dict):
        """Float64 activations that reach `site` when the erasers for the earlier sites are applied."""
        _, seen = forward_with_edits(model, cache, t.arange(len(cache.logits)), edits_for(erasers), capture=(site,), logits=False)
        return seen[site].double()
    
    
    def fresh_reader(x_probe, x_final, l2=protocol.PROBE_L2):
        """Fit a reader on probe-fitting rows and score it on the final role sentences."""
        reader = fit_binary_probe(x_probe, role_labels["probe_train"], l2=l2, steps=protocol.PROBE_STEPS)
        return evaluate_binary_probe(x_final, role_labels["final"], reader)
    
    
    EDGES = {"Q2": [0.5, 0.7, 0.85, 0.93], "Q4": [0.1, 0.4, 0.6, 0.75], "Q5": [0.7, 2, 4, 6]}
    q = {}
    # Q1: COUPLING = 0, so the second coordinate is the concept itself.
    decoupled = t.stack((side_grid, play_concept), 1)
    leace_move = float((apply_eraser(decoupled, fit_leace(decoupled, play_concept[:, None])) - decoupled).square().sum(1).mean())
    q["Q1"] = leace_move
    print(f"Q1: LEACE moves the points by a mean squared distance of {leace_move:.3f}")
    
    # Q2: fit LEACE on 128 rows instead of 512, three subsets to see the spread.
    site6, site9 = protocol.SITES
    train6 = caches["train"].activations(*site6).double()
    probe6 = caches["probe_train"].activations(*site6).double()
    final6 = caches["final"].activations(*site6).double()
    q2_runs = []
    for seed in range(3):
        subset = t.randperm(512, generator=t.Generator().manual_seed(seed))[:128]
        small = fit_leace(train6[subset], F.one_hot(role_labels["train"][subset], 2).double(), svd_atol=protocol.SVD_ATOL)
        q2_runs.append(fresh_reader(apply_eraser(probe6, small), apply_eraser(final6, small))["accuracy"])
    q["Q2"] = q2_runs[0]
    print("Q2 (three 128-row subsets):", [f"{v:.4f}" for v in q2_runs])
    
    # Q3: the three erasers fitted and applied at block 9 / subject instead of 9 / end.
    train9s = caches["train"].activations(9, "subject").double()
    z_train = F.one_hot(role_labels["train"], 2).double()
    q3_erasers = {"A": fit_orthogonal_eraser(train9s, z_train, svd_atol=protocol.SVD_ATOL),
                  "B": fit_leace(train9s, z_train, svd_atol=protocol.SVD_ATOL),
                  "C": fit_leace(train9s, z_train, svd_atol=protocol.SVD_ATOL, shrinkage=protocol.SHRINKAGE)}
    q3 = {name: summarize(run_native_condition(caches["final"], 9, "subject", dict(family=name, eraser=eraser), targets["final"]))["accuracy"]
          for name, eraser in q3_erasers.items()}
    no_edit = dict(mean=train9s.mean(0), left=train9s.new_empty(768, 0), right=train9s.new_empty(0, 768))
    native_accuracy = summarize(run_native_condition(caches["final"], 9, "subject", dict(family="none", eraser=no_edit), targets["final"]))["accuracy"]
    print("Q3:", {k: round(v, 4) for k, v in q3.items()}, "native", round(native_accuracy, 4))
    
    # Q4: LEACE for "is there a card?", fitted on normal photos and cards together.
    q4_runs, q4_words = [], []
    for group in range(5):
        fit_ids, test_ids = (fold != group).nonzero().flatten(), (fold == group).nonzero().flatten()
        x, _ = card_rows(fit_ids, card_words)
        has_card = t.cat([t.zeros(len(fit_ids)), t.ones(len(x))]).long()
        card_eraser = fit_leace(t.cat([plain[fit_ids], x]), F.one_hot(has_card, 2).double())
        x_test, w_test = card_rows(test_ids, card_words)
        answer = clip_answer(apply_eraser(x_test, card_eraser))
        q4_runs.append(float((answer == photo_class[test_ids].repeat_interleave(CARDS)).double().mean()))
        q4_words.append(float((answer == w_test).double().mean()))
    q["Q4"] = float(np.mean(q4_runs))
    print(f"Q4: CLIP names the object on {q['Q4']:.3f} of the cards (five groups: {min(q4_runs):.3f} to {max(q4_runs):.3f}), the word on {np.mean(q4_words):.3f}")
    
    # Q5: erase at both sites at once (each eraser fitted on untouched activations); fresh reader at 9/end.
    eraser6, eraser9 = (condition_bank[site]["LEACE empirical"]["eraser"] for site in ["6/subject", "9/end"])
    both = {}
    for split in ["probe_train", "final"]:
        both[split] = apply_eraser(reaching(caches[split], site9, {site6: eraser6}), eraser9)
    q5 = fresh_reader(both["probe_train"], both["final"])
    only9 = next(row for row in final_results if row["site"] == "9/end" and row["method"] == "LEACE empirical")["new_probe"]
    q["Q5"] = q5["log_loss"]
    print(f"Q5: both sites: log loss {q5['log_loss']:.3f}, accuracy {q5['accuracy']:.3f} (block 9 alone: {only9['log_loss']:.3f}, {only9['accuracy']:.3f})")
    
    checks = {"Q1": "yes" if q["Q1"] > 1e-6 else "no", **{name: letter(q[name], EDGES[name]) for name in EDGES}}
    for name, answer in checks.items():
        assert answer == quiz.questions[name].key, (name, answer, quiz.questions[name].key)
    ranking_key = Ranking.from_values(q3, eps=0.03).key_text
    assert quiz.questions["Q3"].grade(ranking_key)[0] == quiz.questions["Q3"].out_of, ranking_key
    print("The written key matches these runs.")
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q2": [("512 rows", 0.993)],
        "Q4": [(label, np.mean([scores[name]["photo"] for scores in clip_scores])) for label, name in [("no edit", "No edit"), ("LEACE", "LEACE")]],
        "Q5": [("block 9 alone", 5.205), ("constant", math.log(2))],
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.0), constrained_layout=True)
    for ax, name in zip(axes, ["Q2", "Q4", "Q5"]):
        edges, value = EDGES[name], q[name]
        right = max(edges[-1] * 1.3, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
        bounds = [0, *edges, right]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for k in range(5):
            ax.text((bounds[k] + bounds[k + 1]) / 2, 0.9, "abcde"[k], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE[name]:
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
    fig.savefig(assets_dir / "erasure_quiz_runs.png", dpi=160)
    plt.show()

# %%

def fit_sequential_erasers(sites: list, z: t.Tensor, incoming, **fit_kwargs) -> list:
    """One LEACE eraser per site, in block order, each fitted on activations that already carry the earlier edits."""
    erasers = []
    for site in sites:
        erasers.append(fit_leace(incoming(site, erasers), z, **fit_kwargs))
    return erasers

# %%

if MAIN:
    z_train = F.one_hot(role_labels["train"], 2).double()
    sequential = fit_sequential_erasers(
        list(protocol.SITES), z_train,
        lambda site, erasers: reaching(caches["train"], site, dict(zip(protocol.SITES, erasers))),
        svd_atol=protocol.SVD_ATOL)
    at_once = [eraser6, eraser9]
    
    
    def scrub_outcomes(erasers: dict) -> dict:
        """Fresh reader at 9/end, role accuracy and Pile KL when `erasers` (keyed by site) are all applied in one forward pass."""
        earlier = {site: e for site, e in erasers.items() if site != site9}
        x_final, x_probe = (reaching(caches[split], site9, earlier) for split in ["final", "probe_train"])
        if site9 in erasers:
            x_final, x_probe = apply_eraser(x_final, erasers[site9]), apply_eraser(x_probe, erasers[site9])
        result = dict(reader=fresh_reader(x_probe, x_final))
        for task in ["final", "pile"]:
            per_row = []
            for start in range(0, len(caches[task].logits), 24):
                indices = t.arange(start, min(start + 24, len(caches[task].logits)))
                logits, _ = forward_with_edits(model, caches[task], indices, edits_for(erasers))
                per_row.append(compare_model_outputs(logits, caches[task].logits[indices], targets[task][indices]))
            result[task] = summarize({key: t.cat([row[key] for row in per_row]) for key in per_row[0]})
        return result
    
    
    scrubbed = {
        "Block 9 only": scrub_outcomes({site9: eraser9}),
        "Both, fitted on untouched activations": scrub_outcomes({site6: at_once[0], site9: at_once[1]}),
        "Both, fitted in sequence": scrub_outcomes({site6: sequential[0], site9: sequential[1]}),
    }
    print(f"{'':42s} reader acc  reader loss  role acc  Pile KL")
    for name, result in scrubbed.items():
        print(f"{name:42s} {result['reader']['accuracy']:10.3f} {result['reader']['log_loss']:12.3f} {result['final']['accuracy']:9.3f} {result['pile']['kl_from_native']:8.3f}")

# %%

def fit_shuffled_role_erasers(x: t.Tensor, role_labels: t.Tensor, n_draws: int, seed: int, **fit_kwargs) -> list:
    """LEACE erasers fitted on randomly permuted role labels: the null in which the labels mean nothing."""
    generator = t.Generator().manual_seed(seed)
    draws = []
    for _ in range(n_draws):
        shuffled = role_labels[t.randperm(len(role_labels), generator=generator)]
        draws.append(dict(eraser=fit_leace(x, F.one_hot(shuffled, 2).to(x.dtype), **fit_kwargs), labels=shuffled))
    return draws

# %%

if MAIN:
    null_rows = []
    for layer, position in protocol.SITES:
        site = f"{layer}/{position}"
        train_x = caches["train"].activations(layer, position).double()
        probe_x = caches["probe_train"].activations(layer, position).double()
        final_x = caches["final"].activations(layer, position).double()
        for draw, fitted in enumerate(fit_shuffled_role_erasers(train_x, role_labels["train"], 4, seed=77 + layer, svd_atol=protocol.SVD_ATOL)):
            condition = dict(family="Shuffled labels", eraser=fitted["eraser"])
            own = centered_statistics(edit_condition(train_x, condition), F.one_hot(fitted["labels"], 2).double())["cross_covariance"].norm()
            reader = fresh_reader(apply_eraser(probe_x, fitted["eraser"]), apply_eraser(final_x, fitted["eraser"]))
            outcome = {task: summarize(run_native_condition(caches[task], layer, position, condition, targets[task]))
                       for task in ["final", "pile"]}
            null_rows.append(dict(site=site, draw=draw, own_constraint=float(own), reader=reader, role=outcome["final"], pile=outcome["pile"]))
    print(f"{'site':10s} draw  own cross-cov  reader acc  reader loss  role acc  Pile KL")
    for row in null_rows:
        print(f"{row['site']:10s} {row['draw']:4d} {row['own_constraint']:14.2e} {row['reader']['accuracy']:11.3f} {row['reader']['log_loss']:12.3f} {row['role']['accuracy']:9.3f} {row['pile']['kl_from_native']:8.3f}")
    for site in ["6/subject", "9/end"]:
        real = next(r for r in final_results if r["site"] == site and r["method"] == "LEACE empirical")
        print(f"{site}: real LEACE: reader acc {real['new_probe']['accuracy']:.3f}, loss {real['new_probe']['log_loss']:.3f}, role acc {real['final']['accuracy']:.3f}, Pile KL {real['pile']['kl_from_native']:.3f}")

# %%
