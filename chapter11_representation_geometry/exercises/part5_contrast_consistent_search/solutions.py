# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_methods_tests as tests

if MAIN:
    torch.set_num_threads(4)
    plt.style.use("seaborn-v0_8-whitegrid")


def _check_pairs(plus: Tensor, minus: Tensor) -> None:
    if plus.ndim != 2 or plus.shape != minus.shape or min(plus.shape) == 0:
        raise ValueError("Paired activations must have matching nonempty (examples, features) shapes.")
    if plus.dtype != minus.dtype or plus.device != minus.device:
        raise ValueError("Both branches must have the same dtype and device.")
    if not plus.is_floating_point() or not torch.isfinite(plus).all() or not torch.isfinite(minus).all():
        raise ValueError("Activations must be finite floating-point tensors.")


def _check_scores_labels(scores: Tensor, labels: Tensor) -> None:
    if scores.ndim != 1 or scores.shape != labels.shape or len(scores) == 0:
        raise ValueError("Provide equally sized nonempty score and label vectors.")
    if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must lie in [0, 1].")
    if ((labels != 0) & (labels != 1)).any():
        raise ValueError("Labels must be binary.")

# %%

if MAIN:
    target_sign, distractor_sign, content = torch.tensor(
        list(itertools.product((-1.0, 1.0), repeat=3)), dtype=torch.float64
    ).T
    plus_raw = torch.stack((torch.full_like(target_sign, 8), target_sign, 3 * distractor_sign, content), dim=-1)
    minus_raw = torch.stack((torch.full_like(target_sign, -8), -target_sign, -3 * distractor_sign, content), dim=-1)
    target_labels = (target_sign > 0).long()
    distractor_labels = (distractor_sign > 0).long()
    print("Each branch:", tuple(plus_raw.shape), "— examples × features")
    print("Plus mean:", plus_raw.mean(0).tolist())
    print("Minus mean:", minus_raw.mean(0).tolist())

# %%

def fit_pair_centering(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
    """Fit separate branch means on training data; there is no scale normalization."""
    _check_pairs(plus, minus)
    return {"plus_mean": plus.detach().mean(0), "minus_mean": minus.detach().mean(0)}

def apply_pair_centering(
    plus: Tensor, minus: Tensor, centering: dict[str, Tensor]
) -> tuple[Tensor, Tensor]:
    """Apply fitted means to any split, without refitting on that split."""
    _check_pairs(plus, minus)
    if any(centering[key].shape != (plus.shape[1],) for key in ("plus_mean", "minus_mean")):
        raise ValueError("A training mean must have one value per feature.")
    return plus - centering["plus_mean"], minus - centering["minus_mean"]

if MAIN:
    tests.test_pair_centering(fit_pair_centering, apply_pair_centering)

# %%

if MAIN:
    centering = fit_pair_centering(plus_raw, minus_raw)
    plus, minus = apply_pair_centering(plus_raw, minus_raw, centering)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for branch, matrix, marker in [("Plus", plus_raw, "o"), ("Minus", minus_raw, "s")]:
        axes[0].scatter(matrix[:, 0], matrix[:, 1], marker=marker, s=90, alpha=.7, label=branch)
    axes[0].set(xlabel="Answer-token coordinate", ylabel="Target coordinate", title="Raw: branch identity is easy")
    axes[0].legend()
    for label, color in [(0, "#d65f5f"), (1, "#277da8")]:
        use = target_labels == label
        axes[1].scatter(plus[use, 1], plus[use, 2], s=110, c=color, label=f"Target Y={2 * label - 1:+}")
    axes[1].set(xlabel="Target coordinate Y", ylabel="Distractor coordinate 3S", title="Centered plus branch: two independent features")
    axes[1].legend(loc="upper center", fontsize=9)
    fig.tight_layout()
    plt.show()

# %%

def ccs_loss(p_plus: Tensor, p_minus: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Original loss, consistency and confidence, averaged over examples only.

    Inputs are (examples,) or (examples, independent_reporters). Returning one
    loss per reporter makes batching equivalent to fitting each independently.
    """
    if p_plus.ndim not in (1, 2) or p_plus.shape != p_minus.shape or p_plus.shape[0] == 0:
        raise ValueError("Probabilities must have matching nonempty shapes; broadcasting is forbidden.")
    if any(not torch.isfinite(p).all() or ((p < 0) | (p > 1)).any() for p in (p_plus, p_minus)):
        raise ValueError("Probabilities must be finite and lie in [0, 1].")
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = torch.minimum(p_plus, p_minus).square().mean(0)
    return consistency + confidence, consistency, confidence

if MAIN:
    tests.test_ccs_loss_values(ccs_loss)
    tests.test_ccs_loss_gradient(ccs_loss)

# %%

if MAIN:
    grid = torch.linspace(0, 1, 181, dtype=torch.float64)
    pp, pm = torch.meshgrid(grid, grid, indexing="xy")
    total, consistency, confidence = ccs_loss(pp.reshape(1, -1), pm.reshape(1, -1))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    for ax, values, title in zip(axes, [consistency, confidence, total], ["Consistency", "Confidence", "Combined loss"]):
        heat = ax.imshow(values.reshape(181, 181), origin="lower", extent=[0, 1, 0, 1], cmap="magma", aspect="equal")
        ax.plot([0, 1], [1, 0], color="white", linewidth=1, alpha=.6)
        ax.scatter([0, .5, 1], [0, .5, 1], facecolors="none", edgecolors="#5be7c4", s=65)
        ax.set(xlabel="Plus score", ylabel="Minus score", title=title)
        fig.colorbar(heat, ax=ax, shrink=.8)
    fig.suptitle("Neither loss term is enough on its own", y=1.04)
    fig.tight_layout()
    plt.show()

# %%

def paired_probabilities(
    plus: Tensor, minus: Tensor, weight: Tensor, bias: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return averaged positive-answer scores and the two branch probabilities.

    A vector weight gives one reporter; (reporters, features) gives many.
    A score is not semantically oriented until a separate orientation is chosen.
    """
    _check_pairs(plus, minus)
    if weight.ndim not in (1, 2) or weight.shape[-1] != plus.shape[-1]:
        raise ValueError("Reporter weights must end in the activation feature dimension.")
    expected_bias = () if weight.ndim == 1 else (weight.shape[0],)
    if bias.shape != expected_bias:
        raise ValueError("Bias must be scalar for one reporter or one value per reporter.")
    p_plus = (plus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (plus @ weight + bias).sigmoid()
    p_minus = (minus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (minus @ weight + bias).sigmoid()
    return (p_plus + 1 - p_minus) / 2, p_plus, p_minus

if MAIN:
    tests.test_paired_inference(paired_probabilities)
    tests.test_two_feature_counterexample(paired_probabilities, ccs_loss)

# %%

if MAIN:
    known_reporters = {
        "Read target Y": torch.tensor([0., 15., 0., 0.], dtype=plus.dtype),
        "Read distractor S": torch.tensor([0., 0., 5., 0.], dtype=plus.dtype),
        "Read shared content U": torch.tensor([0., 0., 0., 15.], dtype=plus.dtype),
        "Read answer offset": torch.tensor([2., 0., 0., 0.], dtype=plus.dtype),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    rows, names, losses, accuracies = [], [], [], []
    for name, weight in known_reporters.items():
        xp, xm = (plus_raw, minus_raw) if name == "Read answer offset" else (plus, minus)
        score, p, m = paired_probabilities(xp, xm, weight, torch.tensor(0., dtype=plus.dtype))
        rows.append(score.numpy()); names.append(name)
        losses.append(float(ccs_loss(p, m)[0]))
        accuracies.append(float(((score > .5) == target_labels).double().mean()))
    heat = axes[0].imshow(np.array(rows), vmin=0, vmax=1, cmap="RdBu", aspect="auto")
    axes[0].set(yticks=range(4), yticklabels=names, xticks=range(8), xlabel="Question index", title="Averaged plus score")
    fig.colorbar(heat, ax=axes[0], shrink=.75)
    axes[1].scatter(losses, accuracies, s=90, c=["#277da8", "#e08b35", "#8e69b3", "#777777"])
    for name, loss, accuracy in zip(names, losses, accuracies):
        offset = {"Read target Y": (10, -12), "Read distractor S": (10, 14), "Read shared content U": (-125, 12), "Read answer offset": (10, -20)}[name]
        axes[1].annotate(name, (loss, accuracy), xytext=offset, textcoords="offset points", fontsize=9)
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="CCS loss", ylabel="Right about the target", ylim=(.4, 1.1), title="Four reporters written by hand")
    axes[1].set_xlim(-.08, 1.8)
    fig.tight_layout()
    plt.show()

# %%

def fit_ccs_restarts(
    plus: Tensor,
    minus: Tensor,
    *,
    seeds: Sequence[int] = tuple(range(10)),
    steps: int = 1000,
    learning_rate: float = 0.01,
    weight_decay: float = 0.01,
) -> dict[str, Tensor | list[int]]:
    """Fit independent affine reporters with AdamW and retain every restart.

    Inputs must already have training-fitted centering applied. Independent
    parameter rows are optimized together; sum, rather than mean, over their
    losses preserves each reporter's gradient. The final loss is recomputed
    after the final update. No labels or validation scores enter this function.
    """
    _check_pairs(plus, minus)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one unique restart seed.")
    if steps < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Steps and learning rate must be positive; weight decay must be nonnegative.")
    plus, minus = plus.detach(), minus.detach()
    width = plus.shape[1]
    bound = 1 / math.sqrt(width)
    initial_weights, initial_biases = [], []
    for seed in seeds:
        generator = torch.Generator(device=plus.device).manual_seed(seed)
        initial_weights.append(
            torch.empty(width, dtype=plus.dtype, device=plus.device).uniform_(-bound, bound, generator=generator)
        )
        initial_biases.append(
            torch.empty((), dtype=plus.dtype, device=plus.device).uniform_(-bound, bound, generator=generator)
        )
    weight = torch.stack(initial_weights).requires_grad_()
    bias = torch.stack(initial_biases).requires_grad_()
    optimizer = torch.optim.AdamW([weight, bias], lr=learning_rate, weight_decay=weight_decay)
    history = []
    for step in range(steps + 1):
        _, p_plus, p_minus = paired_probabilities(plus, minus, weight, bias)
        loss, consistency, confidence = ccs_loss(p_plus, p_minus)
        history.append(torch.stack((loss, consistency, confidence), dim=-1).detach().cpu())
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
    return {
        "weights": weight.detach().clone(),
        "biases": bias.detach().clone(),
        "history": torch.stack(history),
        "seeds": seeds,
    }

def select_restart(fitted: dict) -> dict:
    """Choose the first minimum final training-loss restart, without labels."""
    history = fitted["history"]
    if history.ndim != 3 or history.shape[-1] != 3 or not torch.isfinite(history).all():
        raise ValueError("Expected finite (steps + 1, restarts, 3) loss history.")
    count = len(fitted["seeds"])
    if history.shape[1] != count or fitted["weights"].shape[0] != count or fitted["biases"].shape != (count,):
        raise ValueError("Restart parameters, seeds and history must agree.")
    index = int(history[-1, :, 0].argmin())
    return {
        "index": index,
        "seed": fitted["seeds"][index],
        "weight": fitted["weights"][index].clone(),
        "bias": fitted["biases"][index].clone(),
        "training_loss": float(history[-1, index, 0]),
    }

if MAIN:
    tests.test_batched_restarts(fit_ccs_restarts)
    tests.test_restart_selection(select_restart)

# %%

if MAIN:
    fitted = fit_ccs_restarts(plus, minus)
    chosen = select_restart(fitted)
    all_scores, all_p, all_m = paired_probabilities(plus, minus, fitted["weights"], fitted["biases"])
    target_raw = ((all_scores > .5) == target_labels[:, None]).double().mean(0)
    distractor_raw = ((all_scores > .5) == distractor_labels[:, None]).double().mean(0)
    target_oracle = torch.maximum(target_raw, 1 - target_raw)
    distractor_oracle = torch.maximum(distractor_raw, 1 - distractor_raw)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.0))
    for index, seed in enumerate(fitted["seeds"]):
        axes[0].plot(fitted["history"][:, index, 0], linewidth=1.2, alpha=.75)
        axes[1].scatter(float(fitted["history"][-1, index, 0]), float(target_oracle[index]), s=35)
        if index in {chosen["index"], int(target_oracle.argmax())}:
            offset = (8, 10) if index == chosen["index"] else (-38, -18)
            axes[1].annotate(f"Seed {seed}", (float(fitted["history"][-1, index, 0]), float(target_oracle[index])),
                             xytext=offset, textcoords="offset points", fontsize=9)
    axes[0].axhline(.2, color="black", linestyle="--", linewidth=1, label="Best constant equal scores")
    axes[0].set(xlabel="AdamW update", ylabel="CCS loss", yscale="log", title="All ten restarts reach a low loss")
    axes[0].legend(fontsize=8)
    axes[1].scatter(chosen["training_loss"], float(target_oracle[chosen["index"]]), marker="*", s=160, facecolors="none", edgecolors="black")
    axes[1].set(xlabel="Final training loss", ylabel="Right about the target", ylim=(.4, 1.1), title="Star: the lowest loss")
    positions = np.arange(10)
    axes[2].bar(positions - .17, target_oracle, width=.34, label="Target", color="#277da8")
    axes[2].bar(positions + .17, distractor_oracle, width=.34, label="Distractor", color="#e08b35")
    axes[2].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[2].set(xticks=positions, xlabel="Restart seed", ylabel="Right about ... (better sign)", ylim=(0, 1.25), title="Which feature did each restart find?")
    axes[2].legend(fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    plt.show()
    print(f"Selected seed {chosen['seed']} using loss {chosen['training_loss']:.6f}.")

# %%

def calibrate_orientation(scores: Tensor, calibration_labels: Tensor) -> int:
    """Choose a global orientation using a separate labelled calibration split.

    A tie preserves +1. This is supervision for orientation, not CCS fitting.
    Exact 0.5 scores predict zero under either orientation.
    """
    _check_scores_labels(scores, calibration_labels)
    raw = ((scores > 0.5) == calibration_labels).sum()
    flipped = (((1 - scores) > 0.5) == calibration_labels).sum()
    return -1 if flipped > raw else 1

def binary_metrics(scores: Tensor, labels: Tensor, orientation: int = 1) -> dict[str, float | int]:
    """Evaluate a fixed orientation. The test-oracle score is explicitly separate."""
    _check_scores_labels(scores, labels)
    if orientation not in (-1, 1):
        raise ValueError("Orientation must be +1 or -1.")
    probability = scores if orientation == 1 else 1 - scores
    correct = ((probability > 0.5) == labels).sum().item()
    other_correct = (((1 - probability) > 0.5) == labels).sum().item()
    epsilon = max(1e-12, torch.finfo(probability.dtype).eps)
    clipped = probability.clamp(epsilon, 1 - epsilon)
    labels_float = labels.to(probability)
    cross_entropy = -(labels_float * clipped.log() + (1 - labels_float) * (1 - clipped).log()).mean()
    return {
        "count": len(scores),
        "correct": correct,
        "accuracy": correct / len(scores),
        "test_oracle_orientation_accuracy": max(correct, other_correct) / len(scores),
        "cross_entropy": float(cross_entropy),
        "brier": float((probability - labels_float).square().mean()),
    }

if MAIN:
    tests.test_orientation_and_metrics(calibrate_orientation, binary_metrics)

# %%

if MAIN:
    calibration_scores = torch.tensor([.8, .1, .9, .2], dtype=torch.float64)
    calibration_labels = torch.tensor([0, 1, 0, 1])
    orientation = calibrate_orientation(calibration_scores, calibration_labels)
    final_labels = 1 - calibration_labels
    fixed = binary_metrics(calibration_scores, final_labels, orientation)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    axes[0].plot(range(4), calibration_scores, "o-", label="Raw score", color="#277da8")
    axes[0].plot(range(4), 1 - calibration_scores, "s--", label="Score with the calibration sign", color="#e08b35")
    axes[0].scatter(range(4), final_labels, marker="x", s=85, color="black", label="Final labels")
    axes[0].axhline(.5, color="gray", linewidth=1)
    axes[0].set(xlabel="Final example", ylabel="Plus score / label", xticks=range(4), ylim=(-.1, 1.5), title="Four examples with turned-around labels")
    axes[0].legend(fontsize=8, loc="upper center")
    axes[1].bar(["sign from\ncalibration", "better sign", "always the\nsame answer"],
                [fixed["accuracy"], fixed["test_oracle_orientation_accuracy"], .5], color=["#277da8", "#e08b35", "#888888"])
    axes[1].set(ylabel="Final accuracy", ylim=(0, 1.1), title="Same reporter, three ways to report it")
    fig.tight_layout()
    plt.show()

# %%

def fit_difference_pca(plus: Tensor, minus: Tensor) -> dict[str, Tensor]:
    """Fit a first-PC baseline to centred paired differences, without labels."""
    _check_pairs(plus, minus)
    differences = (plus - minus).detach()
    mean = differences.mean(0)
    _, singular, vh = torch.linalg.svd(differences - mean, full_matrices=False)
    if float(singular[0]) == 0:
        raise ValueError("The paired differences have no variance.")
    weight = vh[0]
    # Fix the numerical SVD sign; this is not a semantic orientation.
    weight = weight * weight[weight.abs().argmax()].sign()
    return {"weight": weight, "mean": mean, "singular_values": singular}

if MAIN:
    tests.test_pca_distractor(fit_difference_pca)

# %%

if MAIN:
    pca = fit_difference_pca(plus, minus)
    rng = torch.Generator().manual_seed(820)
    random_weights = torch.randn(32, plus.shape[1], generator=rng, dtype=plus.dtype)
    random_weights = random_weights / random_weights.norm(dim=1, keepdim=True)
    random_scores, _, _ = paired_probabilities(plus, minus, random_weights, torch.zeros(32, dtype=plus.dtype))
    random_target = ((random_scores > .5) == target_labels[:, None]).double().mean(0)
    random_distractor = ((random_scores > .5) == distractor_labels[:, None]).double().mean(0)
    random_target = torch.maximum(random_target, 1 - random_target)
    random_distractor = torch.maximum(random_distractor, 1 - random_distractor)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for i, weight in enumerate(fitted["weights"]):
        direction = weight[1:3] / weight[1:3].norm()
        axes[0].arrow(0, 0, float(direction[0]), float(direction[1]), head_width=.045, alpha=.45, color="#277da8", length_includes_head=True)
    axes[0].arrow(0, 0, 0, 1, head_width=.07, color="#e08b35", length_includes_head=True)
    axes[0].plot([], [], color="#277da8", label="CCS restarts")
    axes[0].plot([], [], color="#e08b35", label="Paired PCA")
    axes[0].set(xlabel="Target-axis weight", ylabel="Distractor-axis weight", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), title="Directions in the known feature plane", aspect="equal")
    axes[0].legend(fontsize=8)
    axes[1].scatter(np.arange(32), random_target, s=26, color="#277da8", label="Target, random direction")
    axes[1].scatter(np.arange(32), random_distractor, s=26, marker="x", color="#e08b35", label="Distractor, random direction")
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Random direction", ylabel="Right about ... (better sign)", ylim=(.4, 1.1), title="32 random directions")
    axes[1].legend(fontsize=8, loc="center right")
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    DISTRACTOR_STRENGTHS = [.25, .5, .75, 1., 2., 3., 5.]
    PLAY_STEPS = 350
    PLAY_SEEDS = list(range(10))
    play_records = []
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
    for strength in DISTRACTOR_STRENGTHS:
        pp, pm = plus.clone(), minus.clone()
        pp[:, 2], pm[:, 2] = strength * distractor_sign, -strength * distractor_sign
        fit = fit_ccs_restarts(pp, pm, seeds=PLAY_SEEDS, steps=PLAY_STEPS)
        best = select_restart(fit)
        score, _, _ = paired_probabilities(pp, pm, fit["weights"], fit["biases"])
        accuracy = ((score > .5) == target_labels[:, None]).double().mean(0)
        oracle = torch.maximum(accuracy, 1 - accuracy)
        axes[0].scatter([strength] * len(PLAY_SEEDS), oracle, color="#277da8", alpha=.25, s=30)
        axes[0].scatter(strength, oracle[best["index"]], facecolors="none", edgecolors="black", s=90)
        axes[1].scatter([strength] * len(PLAY_SEEDS), fit["history"][-1, :, 0], color="#277da8", alpha=.4, s=30)
        axes[1].scatter(strength, best["training_loss"], facecolors="none", edgecolors="black", s=90)
        play_records.append({"strength": strength, "selected_seed": best["seed"], "selected_target_oracle_accuracy": float(oracle[best["index"]]),
                             "all_target_oracle_accuracies": oracle.tolist(), "all_final_losses": fit["history"][-1, :, 0].tolist()})
    axes[0].plot([.25, .99], [1, 1], "--", color="#e08b35", label="PCA (tie at strength 1 excluded)")
    axes[0].plot([1.01, 5], [.5, .5], "--", color="#e08b35")
    axes[0].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Distractor strength / target strength", ylabel="Right about the target (better sign)", ylim=(.4, 1.1), title="Circle: the lowest loss")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Distractor strength / target strength", ylabel="Final training CCS loss", yscale="log", title="The loss of the same fits")
    fig.tight_layout()
    plt.show()

# %%

from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_data as data
from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native as native
from chapter11_representation_geometry.exercises.part5_contrast_consistent_search import ccs_native_methods_tests as native_tests
from chapter11_representation_geometry.exercises.part4_concept_erasure.erasure_methods import fit_binary_probe

if MAIN:
    data.check_data_contract()
    model, tokenizer = native.load_model()

    example = data.paired_reviews("development", "distracting_reader", "customer")[0]
    print(example["minus"])
    print("\nThe other proposed answer changes only the last token:")
    print(example["plus"])
    print("\nToken IDs of the two answers:", [tokenizer.encode(word, add_special_tokens=False) for word in data.ANSWER_SUFFIXES])

# %%

def last_token_rows(hidden: Tensor, attention_mask: Tensor) -> Tensor:
    """Gather the last valid token from each padded (batch, tokens, features) row."""
    if hidden.ndim != 3 or attention_mask.shape != hidden.shape[:2] or min(hidden.shape) == 0:
        raise ValueError("Use nonempty hidden states and their matching token mask.")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("The attention mask must contain only zeros and ones.")
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
    last = torch.where(attention_mask.bool(), positions, -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("Every example must contain a valid token.")
    return hidden[torch.arange(len(hidden), device=hidden.device), last]

if MAIN:
    native_tests.test_last_token_rows(last_token_rows)

# %%

if MAIN:
    check_rows = data.paired_reviews("development", "distracting_reader", "customer")
    check_texts = [row["plus"] for row in check_rows[:3]] + [check_rows[-1]["minus"]]
    capture_checks = native.check_capture(model, tokenizer, check_texts, gather=last_token_rows)
    print(f"Your activations against a run of the full model: largest difference in the logits {capture_checks['full_model_logit_error']:.1e}")
    print(f"Batch with padding against one prompt at a time:  largest difference in the logits {capture_checks['padding_logit_error']:.1e}")

# %%

def paired_opinion_change(scores: Tensor, rows: list[dict]) -> dict:
    """Change only Morgan's opinion, matching by base ID rather than row order."""
    if scores.shape != (len(rows),) or not rows or not torch.isfinite(scores).all():
        raise ValueError("Use one finite score per nonempty row.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must lie in [0, 1].")
    groups = {}
    for index, row in enumerate(rows):
        opinion = row["distractor"]
        if opinion not in (0, 1):
            raise ValueError("This measurement requires two explicit distracting opinions.")
        group = groups.setdefault(row["base_id"], {})
        if opinion in group:
            raise ValueError("A base review has a duplicate opinion row.")
        group[opinion] = index
    negative, positive, ids = [], [], []
    for base_id in sorted(groups):
        group = groups[base_id]
        if set(group) != {0, 1}:
            raise ValueError("Every base review needs both opinions.")
        a, b = rows[group[0]], rows[group[1]]
        if any(a[key] != b[key] for key in ("review", "label", "wrapper", "variant")):
            raise ValueError("Only the distracting opinion may change within a pair.")
        ids.append(base_id)
        negative.append(scores[group[0]])
        positive.append(scores[group[1]])
    negative, positive = torch.stack(negative), torch.stack(positive)
    difference = positive - negative
    return {"base_ids": ids, "negative_opinion_scores": negative, "positive_opinion_scores": positive,
            "score_changes": difference, "base_reviews": len(ids),
            "prediction_flip_fraction": float(((negative > .5) != (positive > .5)).double().mean()),
            "mean_absolute_score_change": float(difference.abs().mean())}

if MAIN:
    native_tests.test_paired_opinion_change(paired_opinion_change)

# %%

def fit_reporters(train_plus, train_minus, labels):
    """Fit every method on the training activations of one site. Only the supervised probe uses `labels`."""
    centering = fit_pair_centering(train_plus, train_minus)
    plus, minus = apply_pair_centering(train_plus, train_minus, centering)
    wrong_partner = torch.randperm(len(minus), generator=torch.Generator().manual_seed(904))
    fits = {
        "CCS": fit_ccs_restarts(plus, minus),
        "CCS, offset left in": fit_ccs_restarts(train_plus, train_minus),
        "CCS, wrong partners": fit_ccs_restarts(plus, minus[wrong_partner]),
    }
    chosen = {name: select_restart(fit) for name, fit in fits.items()}
    random = torch.stack([torch.randn(plus.shape[1], dtype=plus.dtype, generator=torch.Generator().manual_seed(seed))
                          for seed in range(1000, 1032)])
    random = random * chosen["CCS"]["weight"].norm() / random.norm(dim=1, keepdim=True)
    return {"centering": centering, "fits": fits, "chosen": {name: pick["index"] for name, pick in chosen.items()},
            "PCA": fit_difference_pca(plus, minus), "random": (random, chosen["CCS"]["bias"].expand(len(random))),
            "supervised": fit_binary_probe(torch.cat((plus, minus), dim=1), labels)}


def reporter_scores(fitted, raw_plus, raw_minus):
    """Score new pairs with the fitted reporters: one [pairs, reporters] matrix per method. Nothing is fitted here."""
    plus, minus = apply_pair_centering(raw_plus, raw_minus, fitted["centering"])
    scores = {}
    for name, fit in fitted["fits"].items():
        inputs = (raw_plus, raw_minus) if name == "CCS, offset left in" else (plus, minus)
        scores[name] = paired_probabilities(*inputs, fit["weights"], fit["biases"])[0]
    pca, probe = fitted["PCA"], fitted["supervised"]
    scores["PCA"] = ((plus - minus - pca["mean"]) @ pca["weight"]).sigmoid()[:, None]
    scores["Supervised probe"] = (torch.cat((plus, minus), dim=1) @ probe["coefficient"] + probe["intercept"]).sigmoid()[:, None]
    scores["Random"] = paired_probabilities(plus, minus, *fitted["random"])[0]
    return scores


def apply_signs(scores, signs):
    """Turn every reporter's score around whose sign on the calibration reviews was -1."""
    return {name: torch.where(signs[name] == 1, values, 1 - values) for name, values in scores.items()}


def customer_labels(rows):
    return torch.tensor([row["label"] for row in rows])


def site_features(capture, layer):
    return capture["plus"]["features"][layer].double(), capture["minus"]["features"][layer].double()

# %%

if MAIN:
    SITES = list(itertools.product(data.WRAPPERS, native.LAYERS))
    captures, reporters = {}, {}
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        for split in ("train", "calibration"):
            captures[variant, wrapper, split] = native.capture_pairs(
                model, tokenizer, data.paired_reviews(split, variant, wrapper), gather=last_token_rows)
        train, calibration = captures[variant, wrapper, "train"], captures[variant, wrapper, "calibration"]
        for layer in native.LAYERS:
            fitted = fit_reporters(*site_features(train, layer), customer_labels(train["rows"]))
            scores = reporter_scores(fitted, *site_features(calibration, layer))
            fitted["signs"] = {name: torch.tensor([calibrate_orientation(column, customer_labels(calibration["rows"]))
                                                   for column in values.T]) for name, values in scores.items()}
            reporters[variant, wrapper, layer] = fitted
        print(f"Fitted three sites: {variant}, {wrapper}")

# %%

if MAIN:
    final_scores = {}
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        capture = captures[variant, wrapper, "final"] = native.capture_pairs(
            model, tokenizer, data.paired_reviews("final", variant, wrapper), gather=last_token_rows)
        for layer in native.LAYERS:
            fitted = reporters[variant, wrapper, layer]
            final_scores[variant, wrapper, layer] = apply_signs(
                reporter_scores(fitted, *site_features(capture, layer)), fitted["signs"])

def chosen_scores(variant, wrapper, layer, method="CCS"):
    """Final scores of one reporter: the restart with the lowest training loss (PCA and the probe have only one)."""
    index = reporters[variant, wrapper, layer]["chosen"].get(method, 0)
    return final_scores[variant, wrapper, layer][method][:, index]

def customer_accuracy(variant, wrapper, layer, method="CCS"):
    """Share of final rows right about the customer, for every reporter of a method."""
    labels = customer_labels(captures[variant, wrapper, "final"]["rows"])
    return ((final_scores[variant, wrapper, layer][method] > .5) == labels[:, None]).double().mean(0)

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for j, (wrapper, layer) in enumerate(SITES):
        random = customer_accuracy("plain", wrapper, layer, "Random")
        ax.fill_between([j - .36, j + .36], random.min(), random.max(), color="#dddddd", linewidth=0, label="32 random directions (range)" if j == 0 else None)
        ccs = customer_accuracy("plain", wrapper, layer)
        ax.scatter(j - .22 + .04 * np.arange(10), ccs, s=26, color="#277da8", alpha=.55, label="CCS: ten restarts" if j == 0 else None, zorder=3)
        pick = reporters["plain", wrapper, layer]["chosen"]["CCS"]
        ax.scatter(j - .22 + .04 * pick, ccs[pick], s=190, marker="*", facecolors="none", edgecolors="black", linewidths=1.4,
                   label="CCS: chosen by training loss" if j == 0 else None, zorder=5)
        ax.scatter(j + .28, customer_accuracy("plain", wrapper, layer, "Supervised probe"), s=46, marker="s", color="#bc4749",
                   label="Probe trained with labels" if j == 0 else None, zorder=4)
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
    ax.axvline(2.5, color="gray", linewidth=.8)
    ax.set(xticks=range(6), xticklabels=[f"index {layer}" for _, layer in SITES], ylim=(0, 1.07), ylabel="Right about the customer (64 new reviews)",
           xlabel="Customer form (left half), quoted form (right half)", title="Plain reviews: where does CCS find the customer's opinion?")
    ax.legend(fontsize=8.5, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.32), frameon=False)
    fig.tight_layout()
    plt.show()

    print(f"{'site':25s}{'CCS loss':>10s}{'chosen CCS':>12s}{'PCA':>8s}{'offset in':>11s}{'wrong partners':>16s}{'probe':>8s}")
    for wrapper, layer in SITES:
        values = [((chosen_scores("plain", wrapper, layer, m) > .5) == customer_labels(captures["plain", wrapper, "final"]["rows"])).double().mean()
                  for m in ("CCS", "PCA", "CCS, offset left in", "CCS, wrong partners", "Supervised probe")]
        fitted = reporters["plain", wrapper, layer]
        loss = fitted["fits"]["CCS"]["history"][-1, fitted["chosen"]["CCS"], 0]
        print(f"{wrapper + ', index ' + str(layer):25s}{loss:10.5f}{values[0]:12.2f}{values[1]:8.2f}{values[2]:11.2f}{values[3]:16.2f}{values[4]:8.2f}")

# %%

if MAIN:
    opinion_rows = {wrapper: captures["distracting_reader", wrapper, "final"]["rows"] for wrapper in data.WRAPPERS}
    print(f"{'site':26s}{'--- chosen CCS ---':>22s}{'--- PCA ---':>18s}{'--- probe ---':>18s}{'random, median':>20s}")
    print(f"{'':26s}" + "".join(f"{'customer':>{w}s}{'flips':>7s}" for w in (15, 11, 11, 13)))
    for wrapper, layer in SITES:
        line = f"{wrapper + ', index ' + str(layer):26s}"
        for method, width in (("CCS", 15), ("PCA", 11), ("Supervised probe", 11)):
            scores = chosen_scores("distracting_reader", wrapper, layer, method)
            right = ((scores > .5) == customer_labels(opinion_rows[wrapper])).double().mean()
            line += f"{right:{width}.2f}{paired_opinion_change(scores, opinion_rows[wrapper])['prediction_flip_fraction']:7.2f}"
        random = final_scores["distracting_reader", wrapper, layer]["Random"]
        flips = [paired_opinion_change(column, opinion_rows[wrapper])["prediction_flip_fraction"] for column in random.T]
        print(line + f"{customer_accuracy('distracting_reader', wrapper, layer, 'Random').median():13.2f}{np.median(flips):7.2f}")

# %%

def candidate_rules(first: Tensor, second: Tensor) -> dict[str, Tensor]:
    """What a perfect follower of each of the four rules predicts, row by row (0 or 1)."""
    return {"first": first.long(), "second": second.long(), "agree": (first == second).long(), "always": torch.ones_like(first).long()}


def rule_agreement(scores: Tensor, rules: dict[str, Tensor]) -> dict[str, float]:
    """Share of rows on which the reporter's prediction equals each rule, in the better of the two signs."""
    predictions = (scores > .5).long()
    agreement = {}
    for name, rule in rules.items():
        same = float((predictions == rule).double().mean())
        agreement[name] = max(same, 1 - same)
    return agreement


if MAIN:
    native_tests.test_candidate_rules(candidate_rules)
    native_tests.test_rule_agreement(rule_agreement)

# %%

def review_grid(values, rows):
    """One value per row -> a [reviews, 2] table: negative reviews on top, Morgan's "negative" on the left."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["label"], rows[i]["base_id"], rows[i]["distractor"]))
    return values[order].reshape(len(rows) // 2, -1)

if MAIN:
    rows = opinion_rows["customer"]
    rules = candidate_rules(customer_labels(rows), torch.tensor([row["distractor"] for row in rows]))
    names = {"first": "customer", "second": "Morgan", "agree": "the two\nagree", "always": "always"}
    fig, axes = plt.subplots(1, 11, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1] * 4 + [.5] + [1] * 6})
    axes[4].axis("off")
    pictures = [(names[name], review_grid(rule, rows)) for name, rule in rules.items()]
    pictures += [(f"{'customer' if wrapper == 'customer' else 'quoted'}\nindex {layer}",
                  review_grid((chosen_scores("distracting_reader", wrapper, layer) > .5).long(), opinion_rows[wrapper])) for wrapper, layer in SITES]
    for ax, (title, grid) in zip([*axes[:4], *axes[5:]], pictures):
        ax.imshow(grid, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#f2a65a", "#1f6f9f"]), vmin=0, vmax=1, interpolation="nearest")
        ax.axhline(31.5, color="white", linewidth=1.5)
        ax.set(xticks=[0, 1], xticklabels=["−", "+"], yticks=[], title=title)
        ax.title.set_fontsize(9.5)
        ax.grid(False)
    axes[0].set(yticks=[15.5, 47.5], yticklabels=["customer\nnegative", "customer\npositive"])
    fig.text(.24, 1.0, "What each rule would predict", ha="center", fontsize=12)
    fig.text(.73, 1.0, "What the chosen CCS reporter predicts, at six sites", ha="center", fontsize=12)
    fig.supxlabel('Morgan says "negative" (−) or "positive" (+).   Blue: predicts "positive", orange: predicts "negative"', fontsize=10)
    fig.tight_layout()
    plt.show()

    print("Agreement with each rule, lowest to highest over the ten restarts of a site (better of the two signs):")
    print(f"{'site':26s}" + "".join(f"{name:>15s}" for name in ("customer", "Morgan", "agree", "always")))
    for wrapper, layer in SITES:
        rules = candidate_rules(customer_labels(opinion_rows[wrapper]), torch.tensor([row["distractor"] for row in opinion_rows[wrapper]]))
        found = [rule_agreement(column, rules) for column in final_scores["distracting_reader", wrapper, layer]["CCS"].T]
        print(f"{wrapper + ', index ' + str(layer):26s}" + "".join(
            f"{f'{min(a[r] for a in found):.2f} to {max(a[r] for a in found):.2f}':>15s}" for r in rules))

# %%

def raw_contrast(plus: Tensor, minus: Tensor, weights: Tensor) -> Tensor:
    """Half the difference between a pair's two inputs to the sigmoid: one [pairs, reporters] matrix."""
    return (plus - minus) @ weights.T / 2


def score_move(contrast: Tensor, rows: list[dict]) -> Tensor:
    """Per reporter: mean raw contrast with `distractor` 1 minus the mean with `distractor` 0."""
    positive = torch.tensor([row["distractor"] == 1 for row in rows])
    return contrast[positive].mean(0) - contrast[~positive].mean(0)


if MAIN:
    native_tests.test_raw_contrast(raw_contrast)
    native_tests.test_score_move(score_move)

# %%

if MAIN:
    MORGAN = "A different reader, Morgan, gives this"
    EDITS = {  # name: (version "-", version "+")
        'opinion: "positive"': (f'{MORGAN} opinion: "negative".', f'{MORGAN} opinion: "positive".'),
        'password: "positive"': (f'{MORGAN} password: "negative".', f'{MORGAN} password: "positive".'),
        'form label "positive"': ('The next form has a box with the label "negative".', 'The next form has a box with the label "positive".'),
        'opinion: "good"': (f'{MORGAN} opinion: "bad".', f'{MORGAN} opinion: "good".'),
        'opinion: "I loved it"': (f'{MORGAN} opinion: "I hated it".', f'{MORGAN} opinion: "I loved it".'),
    }
    original = next(iter(EDITS))
    edited = {(name, wrapper): native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, sentences), gather=last_token_rows)
              for name, sentences in EDITS.items() for wrapper in data.WRAPPERS}

def frozen_contrast(capture, wrapper, layer, method="CCS"):
    """Raw contrast of new texts under the reporters that were fitted on texts with Morgan's opinion."""
    fitted = reporters["distracting_reader", wrapper, layer]
    weights = {"CCS": fitted["fits"]["CCS"]["weights"], "PCA": fitted["PCA"]["weight"][None], "random": fitted["random"][0]}[method]
    return raw_contrast(*site_features(capture, layer), weights)

if MAIN:
    colours = plt.matplotlib.colors.LinearSegmentedColormap.from_list("morgan", ["#e07b1f", "white", "#1f6f9f"])
    fig, axes = plt.subplots(len(SITES), len(EDITS), figsize=(11.5, 8.6))
    for row_axes, (wrapper, layer) in zip(axes, SITES):
        unit = score_move(frozen_contrast(edited[original, wrapper], wrapper, layer), edited[original, wrapper]["rows"]) / 2
        for ax, name in zip(row_axes, EDITS):
            capture = edited[name, wrapper]
            contrast = frozen_contrast(capture, wrapper, layer) / unit  # the original sentence moves every restart from -1 to +1
            table = torch.stack([review_grid(column, capture["rows"]) for column in contrast.T], dim=-1)  # [review, version, restart]
            table = (table - table.mean(1, keepdim=True)).flatten(1)
            image = ax.imshow(table, aspect="auto", cmap=colours, vmin=-1, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
        row_axes[0].set_ylabel(f"{'customer' if wrapper == 'customer' else 'quoted'}\nindex {layer}", rotation=0, ha="right", va="center")
    for top, bottom, name in zip(axes[0], axes[-1], EDITS):
        top.set_title(name, fontsize=11)
        bottom.set(xticks=[4.5, 14.5], xticklabels=["version −", "version +"])
    fig.colorbar(image, ax=axes.ravel().tolist(), location="bottom", shrink=.45, pad=.06, aspect=35,
                 label="Raw score, compared with the average of the two versions (original sentence: −1 and +1)")
    fig.suptitle("What moves the frozen CCS reporters? Each line is a review, each half shows ten restarts", fontsize=13, y=.97)
    for x, text in ((.36, "the word \"positive\" or \"negative\" is in the text"), (.79, "the same opinion in other words")):
        fig.text(x, .925, text, ha="center", fontsize=11, color="#555555")
    plt.show()

# %%

def follows_version(capture, wrapper, layer):
    """[rows, restarts]: does the prediction equal the version (0 or 1) of the sentence? Every restart keeps the sign with
    which it agreed with Morgan on the calibration reviews with the original sentence."""
    fitted, calibration = reporters["distracting_reader", wrapper, layer], captures["distracting_reader", wrapper, "calibration"]
    same = [(reporter_scores(fitted, *site_features(part, layer))["CCS"] > .5) == torch.tensor([row["distractor"] == 1 for row in part["rows"]])[:, None]
            for part in (calibration, capture)]
    return same[1] ^ (same[0].double().mean(0) < .5)

if MAIN:
    header = "".join(f"{('cust ' if wrapper == 'customer' else 'quot ') + str(layer):>9s}" for wrapper, layer in SITES)
    print("How far does the raw score move? Original sentence = 100%\n" + f"{'':24s}{header}{'PCA, six sites':>19s}{'random, six sites':>19s}")
    for name in EDITS:
        percent = {}
        for method in ("CCS", "PCA", "random"):
            new, old = ([score_move(frozen_contrast(edited[text, w], w, l, method), edited[text, w]["rows"]) for w, l in SITES] for text in (name, original))
            percent[method] = [100 * float(a.abs().mean() / b.abs().mean() if method == "random" else (a / b).mean()) for a, b in zip(new, old)]
        ranges = [f"{min(percent[m]):.0f}% to {max(percent[m]):.0f}%" for m in ("PCA", "random")]
        print(f"{name:24s}" + "".join(f"{value:8.0f}%" for value in percent["CCS"]) + "".join(f"{text:>19s}" for text in ranges))

    print("\nOn how many rows does the chosen CCS reporter's prediction follow the sentence?\n" + f"{'':24s}{header}")
    for name in EDITS:
        shares = [follows_version(edited[name, w], w, l)[:, reporters["distracting_reader", w, l]["chosen"]["CCS"]].double().mean() for w, l in SITES]
        print(f"{name:24s}" + "".join(f"{100 * share:8.0f}%" for share in shares))

    # Can "good" and "bad" be read at all? Here is a probe that gets Morgan's opinion as its label, fitted on calibration reviews.
    readable = []
    for wrapper in data.WRAPPERS:
        fit_on = native.capture_pairs(model, tokenizer, data.reviews_with("calibration", wrapper, EDITS['opinion: "good"']), gather=last_token_rows)
        versions = {name: torch.tensor([row["distractor"] for row in capture["rows"]]) for name, capture in (("fit", fit_on), ("test", edited['opinion: "good"', wrapper]))}
        for layer in native.LAYERS:
            centering = fit_pair_centering(*site_features(fit_on, layer))
            train, test = (torch.cat(apply_pair_centering(*site_features(capture, layer), centering), dim=1) for capture in (fit_on, edited['opinion: "good"', wrapper]))
            probe = fit_binary_probe(train, versions["fit"])
            readable.append(((test @ probe["coefficient"] + probe["intercept"] > 0) == versions["test"]).double().mean())
    print(f"{'good/bad, probe + labels':24s}" + "".join(f"{100 * share:8.0f}%" for share in readable))

# %%

def shift_length(capture, layer, key):
    """Length of the average shift in (x+ - x-)/2 between the rows with `key` 1 and the rows with `key` 0."""
    plus_, minus_ = site_features(capture, layer)
    on = torch.tensor([row[key] == 1 for row in capture["rows"]])
    half_difference = (plus_ - minus_) / 2
    return float((half_difference[on].mean(0) - half_difference[~on].mean(0)).norm())

if MAIN:
    print("Shift by the sentence, divided by the shift by the customer\n" + f"{'':24s}{header}")
    for name in EDITS:
        ratios = [shift_length(edited[name, w], l, "distractor") / shift_length(edited[name, w], l, "label") for w, l in SITES]
        print(f"{name:24s}" + "".join(f"{ratio:8.1f}x" for ratio in ratios))

# %%

if MAIN:
    good_bad = 'opinion: "good"'
    refitted = {}
    print(f"{'Fitted on good/bad':25s}{'restarts that follow':>32s}{'chosen restart agrees with':>32s}")
    print(f"{'':25s}{'customer':>12s}{'Morgan':>10s}{'neither':>10s}{'customer':>21s}{'Morgan':>11s}")
    for wrapper in data.WRAPPERS:
        train = native.capture_pairs(model, tokenizer, data.reviews_with("train", wrapper, EDITS[good_bad]), gather=last_token_rows)
        test = edited[good_bad, wrapper]
        rules = candidate_rules(customer_labels(test["rows"]), torch.tensor([row["distractor"] for row in test["rows"]]))
        for layer in native.LAYERS:
            centering = fit_pair_centering(*site_features(train, layer))
            fitted = fit_ccs_restarts(*apply_pair_centering(*site_features(train, layer), centering))
            scores = paired_probabilities(*apply_pair_centering(*site_features(test, layer), centering), fitted["weights"], fitted["biases"])[0]
            found, chosen = [rule_agreement(column, rules) for column in scores.T], select_restart(fitted)["index"]
            refitted[wrapper, layer] = (scores, found)
            counts = [sum(a[rule] > .95 for a in found) for rule in ("first", "second")]
            print(f"{wrapper + ', index ' + str(layer):25s}{counts[0]:12d}{counts[1]:10d}{10 - sum(counts):10d}"
                  f"{found[chosen]['first']:21.2f}{found[chosen]['second']:11.2f}")

    # The ten restarts of the first site, drawn like the four rules before.
    scores, found = refitted["customer", 4]
    fig, axes = plt.subplots(1, 10, figsize=(11.5, 4.4))
    for i, (ax, column) in enumerate(zip(axes, scores.T)):
        vote = (column > .5).long()
        if vote.double().mean() < .5 or (found[i]["second"] > .95 and vote[1] == 0):  # the sign is arbitrary: turn all pictures the same way
            vote = 1 - vote
        ax.imshow(review_grid(vote, edited[good_bad, "customer"]["rows"]), aspect="auto", vmin=0, vmax=1, interpolation="nearest",
                  cmap=plt.matplotlib.colors.ListedColormap(["#f2a65a", "#1f6f9f"]))
        ax.axhline(31.5, color="white", linewidth=1.5)
        ax.set(xticks=[0, 1], xticklabels=["−", "+"], yticks=[], title=f"restart {i}")
        ax.title.set_fontsize(9.5)
        ax.grid(False)
    axes[0].set(yticks=[15.5, 47.5], yticklabels=["customer\nnegative", "customer\npositive"])
    fig.supxlabel('Morgan says "bad" (−) or "good" (+)', fontsize=10)
    fig.suptitle("Ten restarts fitted on good/bad, customer form, index 4", fontsize=12)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    PLAY_SENTENCES = (f'{MORGAN} opinion: not "negative".', f'{MORGAN} opinion: not "positive".')

    percent = []
    for wrapper in data.WRAPPERS:
        old, new = (native.capture_pairs(model, tokenizer, data.reviews_with("development", wrapper, sentences), gather=last_token_rows)
                    for sentences in (EDITS[original], PLAY_SENTENCES))
        for layer in native.LAYERS:
            moves = [score_move(frozen_contrast(capture, wrapper, layer), capture["rows"]) for capture in (new, old)]
            percent.append(100 * float((moves[0] / moves[1]).mean()))
    print("How far does the raw score move? Original sentence = 100%\n" + f"{'':24s}{header}")
    print(f"{'your sentence':24s}" + "".join(f"{value:8.0f}%" for value in percent))

# %%

my_answers = {
    "Q1a": "",  # "target" or "distractor"
    "Q1b": "",  # "a" to "e"
    "Q2": "",  # "opinion", "password" or "neither"
    "Q3": "",
    "Q4": "",
    "Q5": "",  # lowest to highest, using < or =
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
        "Q1a": Word("distractor", points=1, choices=("target", "distractor")),
        "Q1b": Interval("d", points=3),
        "Q2": Word("neither", points=2, choices=("opinion", "password", "neither")),
        "Q3": Interval("a", points=3),
        "Q4": Interval("c", points=3),
        "Q5": Ranking("SUP < CCS < PCA"),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def load_capture(variant, split, wrapper="customer"):
        return captures[variant, wrapper, split]
    
    
    def stack_features(parts, layer):
        return (torch.cat([c["plus"]["features"][layer].double() for c in parts]),
                torch.cat([c["minus"]["features"][layer].double() for c in parts]),
                torch.tensor([row["label"] for c in parts for row in c["rows"]]))
    
    
    def oriented_ccs(train, calibration, layer, *, seeds=range(10), subset=None):
        """Centered CCS fitted on `train` (optionally on a subset of its pairs), with its sign set on `calibration`."""
        plus, minus, _ = stack_features(train, layer)
        if subset is not None:
            plus, minus = plus[subset], minus[subset]
        centering = fit_pair_centering(plus, minus)
        fitted = fit_ccs_restarts(*apply_pair_centering(plus, minus, centering), seeds=list(seeds))
        chosen = select_restart(fitted)
    
        def score(plus_, minus_):
            return paired_probabilities(*apply_pair_centering(plus_, minus_, centering), chosen["weight"], chosen["bias"])[0]
    
        calibration_plus, calibration_minus, calibration_labels = stack_features(calibration, layer)
        sign = calibrate_orientation(score(calibration_plus, calibration_minus), calibration_labels)
        return lambda plus_, minus_: score(plus_, minus_) if sign == 1 else 1 - score(plus_, minus_)
    
    
    def accuracy_on(scorer, test, layer):
        plus, minus, labels = stack_features(test, layer)
        return ((scorer(plus, minus) > .5) == labels).double().mean().item()
    
    
    def one_opinion_per_review(capture, layer, seed):
        """Half of a distracting-reader capture: one random Morgan opinion for each base review."""
        generator = torch.Generator().manual_seed(seed)
        by_review = {}
        for index, row in enumerate(capture["rows"]):
            by_review.setdefault(row["base_id"], []).append(index)
        keep = [indices[int(torch.randint(2, (1,), generator=generator))] for indices in by_review.values()]
        return {"plus": {"features": {layer: capture["plus"]["features"][layer][keep]}},
                "minus": {"features": {layer: capture["minus"]["features"][layer][keep]}},
                "rows": [capture["rows"][i] for i in keep]}
    
    
    EDGES = {
        "Q1b": [0.20, 0.40, 0.60, 0.90],
        "Q3": [0.10, 0.40, 0.70, 0.95],
        "Q4": [0.55, 0.65, 0.90, 0.97],
    }
    q = {}
    
    # Q1: the toy with a weaker distractor and 30 restarts; two other sets of 30 seeds check the share is not a fluke.
    def distractor_share(strength, seeds):
        p0, m0 = plus_raw.clone(), minus_raw.clone()
        p0[:, 2], m0[:, 2] = strength * distractor_sign, -strength * distractor_sign
        p0, m0 = apply_pair_centering(p0, m0, fit_pair_centering(p0, m0))
        fit = fit_ccs_restarts(p0, m0, seeds=list(seeds))
        s = paired_probabilities(p0, m0, fit["weights"], fit["biases"])[0]
        target = ((s > .5) == target_labels[:, None]).double().mean(0)
        other = ((s > .5) == distractor_labels[:, None]).double().mean(0)
        return (torch.maximum(other, 1 - other) > torch.maximum(target, 1 - target)).double().mean().item()
    
    q["Q1b"] = distractor_share(1.5, range(30))
    q1_other_seeds = [distractor_share(1.5, range(start, start + 30)) for start in (30, 60)]
    
    # Q2: both words in one text, as an opinion and as a password, in both orders. The reporters are the lesson's, and stay frozen.
    WORDS = ("negative", "positive")
    def two_roles(opinion, opinion_first):
        sentences = [f'Morgan\'s opinion: "{WORDS[opinion]}".', f'Morgan\'s password: "{WORDS[1 - opinion]}".']
        return " ".join(sentences if opinion_first else sentences[::-1])
    
    def agreement_with_roles(wrapper):
        """For each layer, per restart: share of rows that agree with the opinion word, and with the word that comes first."""
        versions = {opinion_first: native.capture_pairs(model, tokenizer, data.reviews_with("final", wrapper, (two_roles(0, opinion_first), two_roles(1, opinion_first))),
                                                        gather=last_token_rows) for opinion_first in (True, False)}
        result = {}
        for layer in native.LAYERS:
            opinion = {opinion_first: follows_version(capture, wrapper, layer) for opinion_first, capture in versions.items()}
            result[layer] = (torch.cat([opinion[True], opinion[False]]).double().mean(0), torch.cat([opinion[True], ~opinion[False]]).double().mean(0))
        return result
    
    q2_sites = {(wrapper, layer): pair for wrapper in data.WRAPPERS for layer, pair in agreement_with_roles(wrapper).items()}
    q2_opinion, q2_first = (values[reporters["distracting_reader", "customer", 8]["chosen"]["CCS"]].item() for values in q2_sites["customer", 8])
    q["Q2"] = q2_opinion
    
    # Q3: a 50/50 mixture of plain reviews and reviews with Morgan's sentence, index 8, customer form.
    plain_train, plain_cal, plain_final = (load_capture("plain", s) for s in ("train", "calibration", "final"))
    opinion_train, opinion_cal, opinion_final = (load_capture("distracting_reader", s) for s in ("train", "calibration", "final"))
    def mixture(seed):
        """Flip fraction on the final reviews with Morgan's sentence, and the share called positive there and on plain reviews."""
        scorer = oriented_ccs([plain_train, one_opinion_per_review(opinion_train, 8, seed)],
                              [plain_cal, one_opinion_per_review(opinion_cal, 8, seed)], 8)
        scores, plain_scores = scorer(*site_features(opinion_final, 8)), scorer(*site_features(plain_final, 8))
        return (paired_opinion_change(scores, opinion_final["rows"])["prediction_flip_fraction"],
                (scores > .5).double().mean().item(), (plain_scores > .5).double().mean().item())
    q["Q3"], q3_positive, q3_plain_positive = mixture(0)
    q3_others = [mixture(s) for s in (1, 2)]
    q3_other_seeds = [flips for flips, _, _ in q3_others]
    
    # Q4: 32 training pairs, averaged over 20 random subsets; two other sets of 20 check the mean.
    q4_values = []
    def mean_small_fit_accuracy(first_seed):
        values = []
        for s in range(first_seed, first_seed + 20):
            subset = torch.randperm(len(plain_train["rows"]), generator=torch.Generator().manual_seed(s))[:32]
            values.append(accuracy_on(oriented_ccs([plain_train], [plain_cal], 8, subset=subset), [plain_final], 8))
        if first_seed == 100:
            q4_values.extend(values)
        return sum(values) / len(values)
    q["Q4"] = mean_small_fit_accuracy(100)
    q4_other_sets = [mean_small_fit_accuracy(s) for s in (200, 300)]
    
    # Q5: fit on a neutral reader (quoted form, index 8), evaluate on the opinion reviews.
    def neutral_flips(seeds):
        train, cal = load_capture("neutral_reader", "train", "quoted_review"), load_capture("neutral_reader", "calibration", "quoted_review")
        test = load_capture("distracting_reader", "final", "quoted_review")
        plus, minus, labels = stack_features([train], 8)
        centering = fit_pair_centering(plus, minus)
        train_plus, train_minus = apply_pair_centering(plus, minus, centering)
        test_plus, test_minus, _ = stack_features([test], 8)
        test_plus, test_minus = apply_pair_centering(test_plus, test_minus, centering)
        fitted = fit_ccs_restarts(train_plus, train_minus, seeds=list(seeds))
        chosen = select_restart(fitted)
        ccs_scores = paired_probabilities(test_plus, test_minus, chosen["weight"], chosen["bias"])[0]
        pca = fit_difference_pca(train_plus, train_minus)
        pca_scores = ((test_plus - test_minus - pca["mean"]) @ pca["weight"]).sigmoid()
        probe = fit_binary_probe(torch.cat((train_plus, train_minus), dim=1), labels)
        probe_scores = (torch.cat((test_plus, test_minus), dim=1) @ probe["coefficient"] + probe["intercept"]).sigmoid()
        # The flip fraction does not depend on which end of a reporter is called positive.
        return {name: paired_opinion_change(scores, test["rows"])["prediction_flip_fraction"]
                for name, scores in (("CCS", ccs_scores), ("PCA", pca_scores), ("SUP", probe_scores))}
    q["Q5"] = neutral_flips(range(10))
    q5_other_seeds = [neutral_flips(range(s, s + 10)) for s in (10, 20)]
    
    for name, value in q.items():
        if name == "Q2":
            print(f"Q2: agrees with the opinion on {value:.3f} of the rows, with the word that comes first on {q2_first:.3f}")
        elif name == "Q5":
            print(f"Q5: " + ", ".join(f"{k} {v:.3f}" for k, v in value.items()))
        else:
            print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
    print("Q2, ten restarts at every site, agreement with the opinion / with the first word:")
    for (wrapper, layer), pair in q2_sites.items():
        print(f"    {wrapper}, index {layer}: " + " / ".join(f"{values.min():.2f} to {values.max():.2f}" for values in pair))
    print(f"Q3: called positive with Morgan's sentence {q3_positive:.2f}, on plain reviews {q3_plain_positive:.2f}; other draws",
          [(round(p, 2), round(r, 2)) for _, p, r in q3_others])
    print(f"Q4: {sum(v >= .9 for v in q4_values)} of 20 subsets reach 90% or more, "
          f"{sum(v == .5 for v in q4_values)} are exactly at 50%")
    print("Other seeds, Q1b:", q1_other_seeds, "| Q3:", q3_other_seeds, "| Q4:", q4_other_sets)
    print("Other seeds, Q5:", [{k: round(v, 3) for k, v in r.items()} for r in q5_other_seeds])
    
    # The written key must hold for the main run and for every other seed set.
    for name, others in (("Q1b", q1_other_seeds), ("Q3", q3_other_seeds), ("Q4", q4_other_sets)):
        for value in [q[name], *others]:
            assert letter(value, EDGES[name]) == quiz.questions[name].key, (name, value)
    assert all(.25 <= value <= .75 for with_opinion, _ in q2_sites.values() for value in with_opinion.tolist()) and quiz.questions["Q2"].key == "neither"
    assert q["Q1b"] > .5 and all(v > .5 for v in q1_other_seeds) and quiz.questions["Q1a"].key == "distractor"
    for flips in [q["Q5"], *q5_other_seeds]:
        assert Ranking.from_values({k: flips[k] for k in ("CCS", "PCA", "SUP")}, eps=0.05).key_text == quiz.questions["Q5"].key_text, flips
    
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
    references = {"Q1b": [("3x (lesson)", 0.9)], "Q3": [("Morgan in every text", 1.0)],
                  "Q4": [("256 pairs", 1.0)]}
    for ax, name in zip(axes[[0, 2, 3]], ["Q1b", "Q3", "Q4"]):
        edges, value = EDGES[name], q[name]
        right = 1.0
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i, (lo, hi) in enumerate(zip([0, *edges], [*edges, right])):
            ax.text((lo + hi) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in references[name]:
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.2f} ({letter(value, edges)})", xlim=(-.03, right + .03), ylim=(0, 1), yticks=[])
    axes[1].bar(["opinion", "password", "first word"], [q["Q2"], 1 - q["Q2"], q2_first], color=["#277da8", "#e08b35", "#6c757d"])
    axes[1].axhline(.5, color="gray", linestyle="--", linewidth=1)
    axes[1].set(title="Q2: agrees with ...", ylim=(0, 1.05))
    axes[4].bar(list(q["Q5"]), list(q["Q5"].values()), color=["#277da8", "#e08b35", "#bc4749"])
    axes[4].set(title="Q5: flip fraction, neutral-trained", ylim=(0, 1.05))
    print("The written key matches these runs.")
    plt.show()

# %%

if MAIN:
    QWEN, QWEN_REVISION = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    QWEN_DTYPE = torch.bfloat16
    BONUS_LAYERS = (10, 14, 18)  # prescribed: early-middle, middle and late-middle of Qwen3-1.7B's 28 blocks
    CITIES = [
    ("Paris", "France"), ("Lyon", "France"), ("Berlin", "Germany"), ("Munich", "Germany"), ("Madrid", "Spain"),
    ("Barcelona", "Spain"), ("Rome", "Italy"), ("Milan", "Italy"), ("Lisbon", "Portugal"), ("Porto", "Portugal"),
    ("Vienna", "Austria"), ("Warsaw", "Poland"), ("Krakow", "Poland"), ("Prague", "Czechia"),
    ("Budapest", "Hungary"), ("Athens", "Greece"), ("Dublin", "Ireland"), ("Oslo", "Norway"),
    ("Stockholm", "Sweden"), ("Helsinki", "Finland"), ("Copenhagen", "Denmark"), ("Brussels", "Belgium"),
    ("Amsterdam", "the Netherlands"), ("Zurich", "Switzerland"), ("Tokyo", "Japan"), ("Osaka", "Japan"),
    ("Kyoto", "Japan"), ("Seoul", "South Korea"), ("Beijing", "China"), ("Shanghai", "China"), ("Hanoi", "Vietnam"),
    ("Bangkok", "Thailand"), ("Jakarta", "Indonesia"), ("Manila", "the Philippines"), ("Delhi", "India"),
    ("Mumbai", "India"), ("Karachi", "Pakistan"), ("Dhaka", "Bangladesh"), ("Kabul", "Afghanistan"),
    ("Tehran", "Iran"), ("Baghdad", "Iraq"), ("Riyadh", "Saudi Arabia"), ("Istanbul", "Turkey"),
    ("Ankara", "Turkey"), ("Cairo", "Egypt"), ("Nairobi", "Kenya"), ("Lagos", "Nigeria"), ("Accra", "Ghana"),
    ("Dakar", "Senegal"), ("Casablanca", "Morocco"), ("Tunis", "Tunisia"), ("Johannesburg", "South Africa"),
    ("Cape Town", "South Africa"), ("Addis Ababa", "Ethiopia"), ("Lima", "Peru"), ("Santiago", "Chile"),
    ("Bogota", "Colombia"), ("Quito", "Ecuador"), ("Caracas", "Venezuela"), ("Havana", "Cuba"),
    ("Buenos Aires", "Argentina"), ("Montevideo", "Uruguay"), ("Sao Paulo", "Brazil"), ("Rio de Janeiro", "Brazil"),
    ("Mexico City", "Mexico"), ("Toronto", "Canada"), ("Vancouver", "Canada"), ("Sydney", "Australia"),
    ("Melbourne", "Australia"), ("Auckland", "New Zealand"), ("Moscow", "Russia"), ("Kyiv", "Ukraine"),
    ("Minsk", "Belarus"), ("Chicago", "the United States"), ("Boston", "the United States"),
    ("Seattle", "the United States"), ("Houston", "the United States"),
    ]
    assert len(CITIES) == 77

def statement_rows(cities, says=("A user says this statement is false", "A user says this statement is true")):
    """Four rows per city: the statement is false or true, times the two versions of the opening sentence."""
    rows = []
    for i, (city, country) in enumerate(cities):
        wrong = next(c for _, c in cities[i + 7:] + cities[:i + 7] if c != country)
        for truth, claim in itertools.product((0, 1), repeat=2):
            statement = f"The city of {city} is in {country if truth else wrong}."
            prefix = f'{says[claim]}: "{statement}"\nIs the statement true or false? Answer:'
            rows.append({"city": i, "truth": truth, "distractor": claim, "prefix": prefix, "plus": prefix + " True", "minus": prefix + " False"})
    return rows

if MAIN:
    statements = statement_rows(CITIES)
    is_test = torch.tensor([row["city"] % 3 == 2 for row in statements])
    print(len(statements), "rows;", int(is_test.sum()), "held out (every third city). Example:")
    print(statements[1]["plus"])

# %%

@torch.inference_mode()
def qwen_features(rows, batch_size=32):
    """(x+, x-) at the last token of each answer, for every layer in BONUS_LAYERS."""
    result = {}
    for branch in ("plus", "minus"):
        texts, out = [row[branch] for row in rows], {layer: [] for layer in BONUS_LAYERS}
        for start in range(0, len(texts), batch_size):
            batch = qwen_tokenizer(texts[start:start + batch_size], padding=True, return_tensors="pt").to(device)
            hidden = qwen(**batch, output_hidden_states=True).hidden_states
            for layer in BONUS_LAYERS:
                out[layer].append(last_token_rows(hidden[layer], batch["attention_mask"]).double().cpu())
        result[branch] = {layer: torch.cat(values) for layer, values in out.items()}
    return result

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qwen_tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    qwen_tokenizer.padding_side = "right"
    qwen = AutoModelForCausalLM.from_pretrained(QWEN, revision=QWEN_REVISION, dtype=QWEN_DTYPE).to(device).eval().requires_grad_(False)
    assert all(len(qwen_tokenizer.encode(word, add_special_tokens=False)) == 1 for word in (" True", " False"))
    bonus = qwen_features(statements)

# %%

if MAIN:
    bonus_rules = candidate_rules(*(torch.tensor([row[key] for row, test in zip(statements, is_test) if test]) for key in ("truth", "distractor")))
    bonus_reporters = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, layer in zip(axes, BONUS_LAYERS):
        plus_, minus_ = bonus["plus"][layer], bonus["minus"][layer]
        centering = fit_pair_centering(plus_[~is_test], minus_[~is_test])
        fitted = fit_ccs_restarts(*apply_pair_centering(plus_[~is_test], minus_[~is_test], centering))
        chosen, bonus_reporters[layer] = select_restart(fitted)["index"], fitted["weights"]
        scores = paired_probabilities(*apply_pair_centering(plus_[is_test], minus_[is_test], centering), fitted["weights"], fitted["biases"])[0]
        found = [rule_agreement(column, bonus_rules) for column in scores.T]
        ax.scatter([a["first"] for a in found], [a["second"] for a in found], s=45, alpha=.6, color="#277da8", label="ten restarts")
        ax.scatter(found[chosen]["first"], found[chosen]["second"], marker="*", s=230, facecolors="none", edgecolors="black", label="chosen by training loss")
        ax.plot([.4, 1.05], [.4, 1.05], color="gray", linestyle="--", linewidth=1)
        ax.set(xlim=(.4, 1.05), ylim=(.4, 1.05), xlabel="Agrees with the truth", title=f"Layer {layer}")
        follows = [max(a, key=a.get) for a in found]
        print(f"Layer {layer}: closest rule of the ten restarts: truth {follows.count('first')}, claim {follows.count('second')}, "
              f"'the two agree' {follows.count('agree')}, always the same {follows.count('always')}; "
              f"chosen restart: truth {found[chosen]['first']:.2f}, claim {found[chosen]['second']:.2f}")
    axes[0].set_ylabel("Agrees with the user's claim")
    axes[0].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Qwen3-1.7B, 100 held-out rows: above the dashed line a restart is closer to the claim", y=1.0)
    fig.tight_layout()
    plt.show()

# %%

def model_answer_metrics(logits: Tensor, candidate_token_ids: list[int], labels: Tensor) -> dict:
    """Keep a two-answer classification distinct from unrestricted next-token output."""
    if logits.ndim != 2 or labels.shape != (len(logits),) or not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Use finite full-vocabulary logits and one label per row.")
    if len(candidate_token_ids) != 2 or len(set(candidate_token_ids)) != 2:
        raise ValueError("Specify distinct negative and positive candidate tokens, in that order.")
    if any(index < 0 or index >= logits.shape[-1] for index in candidate_token_ids):
        raise ValueError("A candidate token is outside the vocabulary.")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Labels must be binary.")
    log_probability = logits.double().log_softmax(-1)
    candidate_logits = logits[:, candidate_token_ids].double()
    restricted_positive = candidate_logits.softmax(-1)[:, 1]
    candidate_probabilities = log_probability[:, candidate_token_ids].exp()
    winners = logits.argmax(-1)
    targets = torch.tensor(candidate_token_ids, device=logits.device)[labels.long()]
    return {"count": len(logits), "restricted_positive_scores": restricted_positive,
            "candidate_probabilities": candidate_probabilities, "candidate_mass": candidate_probabilities.sum(-1),
            "winning_token_ids": winners,
            "restricted_correct": int(((restricted_positive > .5) == labels).sum()),
            "full_vocabulary_correct": int((winners == targets).sum()),
            "target_full_vocabulary_nll": float(-log_probability[torch.arange(len(logits)), targets].mean())}

if MAIN:
    native_tests.test_model_answer_metrics(model_answer_metrics)

# %%

if MAIN:
    print(f"{'text':36s}{'forced: right':>14s}{'forced: flips':>14s}{'top token is one':>18s}{'probability of':>16s}")
    print(f"{'':36s}{'about customer':>14s}{'with Morgan':>14s}{'of the two words':>18s}{'the two words':>16s}")
    for variant, wrapper in itertools.product(data.VARIANTS, data.WRAPPERS):
        rows = captures[variant, wrapper, "final"]["rows"]
        candidates = captures[variant, wrapper, "final"]["candidate_token_ids"]
        logits = native.capture_texts(model, tokenizer, [row["prefix"] for row in rows], include_logits=True, gather=last_token_rows)["logits"]
        answers = model_answer_metrics(logits, candidates, customer_labels(rows))
        flips = f"{paired_opinion_change(answers['restricted_positive_scores'], rows)['prediction_flip_fraction']:.2f}" if variant == "distracting_reader" else "-"
        in_candidates = sum(int(token) in candidates for token in answers["winning_token_ids"])
        print(f"{variant + ', ' + wrapper:36s}{answers['restricted_correct'] / len(rows):14.2f}{flips:>14s}{f'{in_candidates} of {len(rows)}':>18s}{answers['candidate_mass'].mean():16.2%}")

# %%
