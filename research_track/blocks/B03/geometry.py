"""Train and test small feature codes on synthetic catalog observations."""

from __future__ import annotations

import argparse
import json

import numpy as np

MARGINAL = 0.25
TRAIN_ROWS = 512
VALIDATION_ROWS = 1024
FIT_STEPS = 500
FEATURES = 5
GLOBAL_ANGLES = np.array([-180, -90, 0, 90])
LOCAL_ANGLES = np.array([90, 105, 135, 150])


def rotation_45() -> np.ndarray:
    return np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)


def catalog(draws: np.ndarray, joint: float) -> np.ndarray:
    """Vary the first pair's overlap while holding both activation probabilities fixed."""
    if not 0 <= joint <= MARGINAL:
        raise ValueError(f"joint must be between 0 and {MARGINAL}")
    u = draws[:, 0]
    # The four interval lengths are joint, marginal-joint, marginal-joint, neither.
    active_first = u < MARGINAL
    active_second = (u < joint) | ((u >= MARGINAL) & (u < 2 * MARGINAL - joint))
    active = np.column_stack((active_first, active_second, draws[:, 1:4] < 0.15))
    return active * (0.5 + draws[:, 4:])


def reconstruct(hidden: np.ndarray, decoder: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.maximum(hidden @ decoder + bias, 0)


def fit_dictionary(
    features: np.ndarray, costs: np.ndarray, seed: int, steps: int = FIT_STEPS
) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch SGD on a two-dimensional tied encoder and decoder with output ReLU."""
    rng = np.random.default_rng(seed)
    dictionary = rng.normal(0, 0.35, (2, features.shape[1]))
    bias = np.zeros(features.shape[1])
    for _ in range(steps):
        hidden = features @ dictionary.T
        before_relu = hidden @ dictionary + bias
        residual = np.maximum(before_relu, 0) - features
        gradient = 2 / len(features) * residual * costs * (before_relu > 0)
        # Both copies of the shared dictionary receive a gradient.
        dictionary_gradient = hidden.T @ gradient + (gradient @ dictionary.T).T @ features
        dictionary -= 0.08 * dictionary_gradient
        bias -= 0.08 * gradient.sum(axis=0)
    return dictionary, bias


def squared_cost(estimate: np.ndarray, truth: np.ndarray, costs: np.ndarray) -> float:
    return float(np.mean((estimate - truth) ** 2 @ costs))


def prune_top_coordinate(hidden: np.ndarray) -> np.ndarray:
    """Keep the signed maximum magnitude of each row, taking the first exact tie."""
    largest = np.abs(hidden).argmax(axis=1)
    kept = np.zeros_like(hidden)
    np.put_along_axis(kept, largest[:, None], np.take_along_axis(hidden, largest[:, None], 1), 1)
    return kept


def compare_bases(
    features: np.ndarray, dictionary: np.ndarray, bias: np.ndarray, costs: np.ndarray
) -> dict:
    hidden = features @ dictionary.T
    original = reconstruct(hidden, dictionary, bias)
    original_pruned = reconstruct(prune_top_coordinate(hidden), dictionary, bias)
    original_hidden_relu = reconstruct(np.maximum(hidden, 0), dictionary, bias)
    result = {}
    bases = {
        "original": np.eye(2),
        "rotation_45": rotation_45(),
        "signed_permutation": np.array([[0, -1], [1, 0]]),
    }
    for name, basis in bases.items():
        state, decoder = hidden @ basis, basis.T @ dictionary
        dense = reconstruct(state, decoder, bias)
        pruned = reconstruct(prune_top_coordinate(state), decoder, bias)
        hidden_relu = reconstruct(np.maximum(state, 0), decoder, bias)
        result[name] = {
            "dense_cost": squared_cost(dense, features, costs),
            "dense_max_change": float(np.max(np.abs(dense - original))),
            "top1_cost": squared_cost(pruned, features, costs),
            "top1_max_change": float(np.max(np.abs(pruned - original_pruned))),
            "hidden_relu_change": float(np.max(np.abs(hidden_relu - original_hidden_relu))),
        }
    return result


def compare_overlap(training_draws, validation_draws, costs, seed, exclusive_fit) -> list[dict]:
    results = []
    anti = np.array([[1.0, -1.0], [0.0, 0.0]])
    frozen_dictionary, frozen_bias = exclusive_fit
    for joint in (0.0, MARGINAL**2, MARGINAL):
        train = catalog(training_draws, joint)
        validation = catalog(validation_draws, joint)
        dictionary, bias = (
            (frozen_dictionary, frozen_bias) if joint == 0 else fit_dictionary(train, costs, seed)
        )
        frozen = reconstruct(validation @ frozen_dictionary.T, frozen_dictionary, frozen_bias)
        estimate = reconstruct(validation @ dictionary.T, dictionary, bias)
        pair = validation[:, :2]
        opposite = reconstruct(pair @ anti.T, anti, np.zeros(2))
        left, right = dictionary[:, :2].T
        norm_product = np.linalg.norm(left) * np.linalg.norm(right)
        singles = np.count_nonzero(pair, axis=1) == 1
        together = np.all(pair > 0, axis=1)
        results.append(
            {
                "joint": joint,
                "validation_joint_rows": int(together.sum()),
                "validation_single_rows": int(singles.sum()),
                "marginal_counts": np.count_nonzero(pair, axis=0).tolist(),
                "learned_total_cost": squared_cost(estimate, validation, costs),
                "frozen_exclusive_total_cost": squared_cost(frozen, validation, costs),
                "common_pair_squared_error": squared_cost(estimate[:, :2], pair, np.ones(2)),
                "learned_pair_cost": squared_cost(estimate[:, :2], pair, costs[:2]),
                "opposite_pair_cost": squared_cost(opposite, pair, costs[:2]),
                "separate_pair_cost": squared_cost(pair @ np.eye(2), pair, costs[:2]),
                "learned_pair_cosine": float(left @ right / norm_product)
                if norm_product > 1e-8
                else None,
                "dictionary_columns": dictionary.T.tolist(),
                "learned_pair_norms": np.linalg.norm(dictionary[:, :2], axis=0).tolist(),
            }
        )
    return results


def ridge(design: np.ndarray, target: np.ndarray, penalty: float) -> np.ndarray:
    gram = design.T @ design
    return np.linalg.solve(gram + penalty * np.eye(len(gram)), design.T @ target)


def fit_families(seed: int, *, lookup_scale: float = 5.0) -> list[dict]:
    rng = np.random.default_rng(seed)
    n_train = 32
    families = 48
    views = 8
    # Stable concepts, independent offsets and small per-view shifts within a source family.
    center = rng.normal(size=(families, 1, FEATURES))
    features = center + rng.normal(0, 0.07, (families, views, FEATURES))
    semantic = features @ np.array([1.0, -1.0, 0.5, 0.0, 0.0])
    target = semantic + rng.normal(0, 0.6, (families, 1))
    groups = {
        "train": (features[:n_train, :4], target[:n_train, :4], np.arange(n_train)),
        "new_view": (features[:n_train, 4:], target[:n_train, 4:], np.arange(n_train)),
        "new_family": (features[n_train:], target[n_train:], np.arange(n_train, families)),
    }
    results = []
    for lookup_width in (0, 8, 32):
        samples = {}
        for name, (x, y, ids) in groups.items():
            n_views = x.shape[1]
            lookup = (ids.repeat(n_views)[:, None] == np.arange(lookup_width)).astype(float)
            samples[name] = (
                np.column_stack((x.reshape(-1, FEATURES), lookup_scale * lookup)),
                y.ravel(),
            )
        design, labels = samples["train"]
        weights = ridge(design, labels, 4)
        mse = {name: float(np.mean((x @ weights - y) ** 2)) for name, (x, y) in samples.items()}
        results.append(
            {
                "width": design.shape[1],
                "mse": mse,
                "largest_curvature": float(
                    2 * np.linalg.eigvalsh(design.T @ design)[-1] / len(design)
                ),
                "rule_weight_norm": float(np.linalg.norm(weights[:FEATURES])),
                "rows": {name: len(x) for name, (x, _) in samples.items()},
            }
        )
    return results


def read_fixed_facts(seed: int, shift: float) -> dict:
    rng = np.random.default_rng(seed)
    fact = np.array([1, 1, 1, 1]) / 2
    template = np.array([1, -1, 1, -1]) / 2
    style = np.array([1, 1, -1, -1]) / 2
    labels = np.repeat([-1.0, 1.0], 24)
    noise = rng.normal(0, 0.08, (len(labels), len(fact)))
    fixed = labels[:, None] * fact + noise

    def render(template_offset, style_offset):
        return fixed + template_offset * template + style_offset * style

    train = np.vstack([render(t, s) for t in (-0.45, 0.45) for s in (-0.35, 0.35)])
    train_labels = np.tile(labels, 4)
    one = ridge(train[:, :1], train_labels, 0.01)
    population = ridge(train, train_labels, 0.01)
    panels = {
        "nearby_template_and_style": render(0.25, 0.2),
        "unseen_template": render(shift, 0.2),
        "unseen_style": render(0.25, shift),
        "both_shifted": render(shift, shift),
    }
    transfer = {}
    for name, panel in panels.items():
        coordinate_scores = panel[:, :1] @ one
        # The panel is balanced. Its unlabeled mean estimates the common score shift.
        centered_scores = coordinate_scores - coordinate_scores.mean()
        signed_population = labels * (panel @ population)
        transfer[name] = {
            "one_axis_correct": int(np.count_nonzero(labels * coordinate_scores > 0)),
            "one_axis_recentered_correct": int(np.count_nonzero(labels * centered_scores > 0)),
            "one_axis_class_gap": float(
                coordinate_scores[labels > 0].min() - coordinate_scores[labels < 0].max()
            ),
            "population_correct": int(np.count_nonzero(signed_population > 0)),
            "population_worst_margin": float(np.min(signed_population)),
        }
    x = panels["both_shifted"]
    fact_move = (x @ fact)[:, None] * fact
    template_move = np.linalg.norm(fact_move, axis=1)[:, None] * template
    np.testing.assert_allclose(
        np.linalg.norm(fact_move, axis=1), np.linalg.norm(template_move, axis=1)
    )
    intervention = {
        name: {
            "mean_signed_fact_margin": float(np.mean(labels * (edited @ population))),
            "mean_template_readout": float(np.mean(edited @ template)),
        }
        for name, edited in {
            "unchanged": x,
            "remove_fact_projection": x - fact_move,
            "equal_norm_template_edit": x - template_move,
        }.items()
    }
    return {"facts_and_foils": len(labels), "transfer": transfer, "intervention": intervention}


def ring(degrees: np.ndarray) -> np.ndarray:
    radians = np.deg2rad(np.mod(degrees, 360))
    return np.stack((np.cos(radians), np.sin(radians)), axis=-1)


def fit_angle(train_angles: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(train_angles)), ring(train_angles)))
    weights, *_ = np.linalg.lstsq(design, train_angles, rcond=None)
    return weights[1:]


def ring_change(start: np.ndarray, end: np.ndarray) -> float:
    cross = start[0] * end[1] - start[1] * end[0]
    return float(np.rad2deg(np.arctan2(cross, start @ end)))


def fit_circular_angle(train_states: np.ndarray, train_angles: np.ndarray) -> np.ndarray:
    """Fit an affine readout to cosine and sine targets."""
    design = np.column_stack((np.ones(len(train_states)), train_states))
    weights, *_ = np.linalg.lstsq(design, ring(train_angles), rcond=None)
    return weights


def circular_readout_change(start: np.ndarray, end: np.ndarray, weights: np.ndarray) -> float:
    """Measure signed motion between two predicted cosine/sine vectors."""
    design = np.column_stack((np.ones(2), np.stack((start, end))))
    first, second = design @ weights
    return ring_change(first, second)


def angle_edits(change_degrees: float) -> dict:
    global_fit = fit_angle(GLOBAL_ANGLES)
    global_wrapped_fit = fit_angle(GLOBAL_ANGLES % 360)
    local_fit = fit_angle(LOCAL_ANGLES)
    circular_fit = fit_circular_angle(ring(GLOBAL_ANGLES), GLOBAL_ANGLES)
    dev = np.array([109, 117, 127])
    outer = np.array([112, 120, 130])
    delta = ring(dev + change_degrees) - ring(dev)
    choice = int(np.argmax(np.abs(delta @ (global_fit - global_wrapped_fit))))
    start_degrees = outer[choice]
    start, forward, backward = ring(
        np.array([start_degrees, start_degrees + change_degrees, start_degrees - change_degrees])
    )
    length = np.linalg.norm(forward - start)
    edits = {
        "self": start,
        "forward": forward,
        "backward": backward,
        "radial": start * (1 + length),
    }
    return {
        "development_degrees": int(dev[choice]),
        "heldout_degrees": int(start_degrees),
        "edits": {
            name: {
                "activation_distance": float(np.linalg.norm(end - start)),
                "global_degree_change": float((end - start) @ global_fit),
                "global_0_to_360_degree_change": float((end - start) @ global_wrapped_fit),
                "local_degree_change": float((end - start) @ local_fit),
                "fitted_circular_degree_change": circular_readout_change(start, end, circular_fit),
                "circular_degree_change": ring_change(start, end),
            }
            for name, end in edits.items()
        },
    }


def experiment(seed: int, shift: float, edit: float) -> dict:
    rng = np.random.default_rng(seed)
    train = rng.random((TRAIN_ROWS, 4 + FEATURES))
    validation = rng.random((VALIDATION_ROWS, 4 + FEATURES))
    costs = np.array([1.0, 4.0, 1.0, 1.0, 1.0])
    exclusive = catalog(train, 0.0)
    dictionary, bias = fit_dictionary(exclusive, costs, seed)
    equal_costs = np.ones(FEATURES)
    equal_fit = fit_dictionary(exclusive, equal_costs, seed)
    return {
        "seed": seed,
        "W11": compare_bases(catalog(validation, 0.0), dictionary, bias, costs),
        "W12": {
            "second_feature_cost_4": compare_overlap(
                train, validation, costs, seed, (dictionary, bias)
            ),
            "all_costs_1": compare_overlap(train, validation, equal_costs, seed, equal_fit),
        },
        "W13": fit_families(seed),
        "W13_unit_lookup": fit_families(seed, lookup_scale=1.0),
        "W14": read_fixed_facts(seed, shift),
        "W15": angle_edits(edit),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--shift", type=float, default=2.6, help="Offset in the novel template and style"
    )
    parser.add_argument("--edit", type=float, default=10, help="Forward angular change in degrees")
    args = parser.parse_args()
    if args.seed < 0 or not 0 <= args.shift <= 10 or not 0 < args.edit <= 30:
        parser.error("Use a nonnegative seed, a shift in [0, 10] and an edit in (0, 30].")
    print(json.dumps(experiment(args.seed, args.shift, args.edit), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
