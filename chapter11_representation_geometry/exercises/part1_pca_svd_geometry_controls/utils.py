"""Plumbing for [11.1] PCA, SVD and Geometry Controls: prompts, model loading, batching, the calendar study and plots.

The methods the lesson teaches (PCA, probes, edits, scoring) are written by you in the notebook. This module only
runs them: the functions here take a `learner` namespace holding your functions and call them.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t

MODEL_ID = "mistralai/Mistral-7B-v0.1"
REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
BATCH_SIZE = 32
# The layer inputs, chosen on the development prompts in an earlier run. In the run on the page, weekdays peak at 11 by one prompt.
LAYERS = {"weekday": 16, "month": 10}
SHIFT = 2  # the main comparison moves the start two days (or months) along the calendar
NULL_DRAWS = 32  # random-control draws per null condition
ORDER_NULL_DRAWS = 512  # class-order permutations for the circular-order test

NAMES = {
    "weekday": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "month": (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ),
}
NUMBERS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")
TRAIN_OFFSETS = {"weekday": [1, 2, 3], "month": [1, 2, 3, 4, 5, 6]}
DEV_OFFSETS = {"weekday": [4, 5, 6, 7], "month": [7, 8, 9, 10, 11, 12]}
TRAIN_TEMPLATES = {
    "weekday": "Let's do some days of the week math. {interval} from {name} is",
    "month": "Let's do some calendar math. {interval} from {name} is",
}
FINAL_TEMPLATES = {
    "weekday": [
        "Consider the weekdays. {interval} from {name} is",
        "Let us work out the day. {interval} after {name} is",
        "Calendar arithmetic: {interval} from {name} is",
    ],
    "month": [
        "Consider the calendar. {interval} from {name} is",
        "Let us work out the month. {interval} after {name} is",
        "Calendar arithmetic: {interval} from {name} is",
    ],
}
LABELS = {
    "baseline": "Original", "mean_only": "Mean only", "pure_coordinate": "Pure coordinate edit",
    "centered_mean_ablated": "Centered plane + mean", "author_raw_mean_ablated": "Paper's plane + mean",
    "full_donor": "Full donor residual", "pca5_donor": "Five-PC donor",
    "same_rank_random_donor_plane": "Random rank-two donor", "equal_norm_random_edit": "Equal-norm random edit",
    "class_order_permuted_circular_probe": "Permuted calendar order",
}
COLORS = {
    "baseline": "#707c86", "mean_only": "#a38871", "pure_coordinate": "#37688c", "centered_mean_ablated": "#a470a5",
    "author_raw_mean_ablated": "#b64e32", "full_donor": "#438579", "pca5_donor": "#c49c45",
    "same_rank_random_donor_plane": "#8c969e", "equal_norm_random_edit": "#9276a3",
    "class_order_permuted_circular_probe": "#b99d63", "decoding": "#2b2b2b",
}
SHORT = {family: [name[:3] for name in names] for family, names in NAMES.items()}


# --- Prompts ------------------------------------------------------------------------------------------------------------


def calendar_rows(family: str, split: str) -> list[dict]:
    """One row per template, start and offset, with the character span of the starting word."""
    names = NAMES[family]
    if split == "final":
        templates, offsets = FINAL_TEMPLATES[family], range(1, len(names) + 1)
    elif split in ("train", "development"):
        templates = [TRAIN_TEMPLATES[family]]
        offsets = (TRAIN_OFFSETS if split == "train" else DEV_OFFSETS)[family]
    else:
        raise ValueError("Choose train, development or final.")
    rows = []
    for template_index, template in enumerate(templates):
        for start, name in enumerate(names):
            for offset in offsets:
                unit = "day" if family == "weekday" else "month"
                # The paper's month task writes "One months"; training and development keep it for parity.
                plural = offset != 1 or (family == "month" and split != "final")
                interval = NUMBERS[offset] + " " + unit + ("s" if plural else "")
                prompt = template.format(interval=interval, name=name)
                left = prompt.rindex(name)
                rows.append({
                    "id": f"{split}/{family}/template{template_index}/start{start}/offset{offset}",
                    "family": family, "split": split, "template_index": template_index, "start": start,
                    "offset": offset, "answer": (start + offset) % len(names), "prompt": prompt,
                    "source_span": [left, left + len(name)],
                })
    return rows


def paired_donor_indices(rows: list[dict], shift: int, period: int) -> list[int]:
    """For every row, the index of the row with the same template and offset whose start is `shift` further on."""
    lookup = {(row["template_index"], row["start"], row["offset"]): i for i, row in enumerate(rows)}
    return [lookup[row["template_index"], (row["start"] + shift) % period, row["offset"]] for row in rows]


# --- The model ----------------------------------------------------------------------------------------------------------


def load_mistral():
    """Mistral 7B at its pinned revision in bfloat16 on the GPU (about 14.5 GB the first time, then cached)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.bfloat16, attn_implementation="sdpa")
    return tokenizer, model.to("cuda").eval()


def encode_batch(tokenizer, rows: list[dict], device, learner):
    """Tokenize left-padded prompts and find the starting word in each row from the tokenizer's offsets."""
    encoded = tokenizer([row["prompt"] for row in rows], padding=True, return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")
    spans = t.tensor([row["source_span"] for row in rows])
    positions = learner.positions_from_spans(offsets, encoded["attention_mask"], spans)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    if not encoded["attention_mask"][:, -1].bool().all():
        raise ValueError("Use left padding so the last model position is a real prediction position.")
    return encoded, positions.to(device)


def choice_token_ids(tokenizer, family: str) -> t.Tensor:
    """One token id per calendar word; every word must be a single token."""
    tokens = [tokenizer.encode(name, add_special_tokens=False) for name in NAMES[family]]
    if not all(len(ids) == 1 for ids in tokens):
        raise ValueError("Every answer must be one model token.")
    return t.tensor([ids[0] for ids in tokens])


@t.inference_mode()
def capture_calendar_data(model, tokenizer, learner) -> dict[str, SimpleNamespace]:
    """Run every prompt once and keep the starting word's residual at every block input, plus the answers."""
    device = next(model.parameters()).device
    boundaries = [*model.model.layers, model.model.norm]
    data = {}
    for family in NAMES:
        ids = choice_token_ids(tokenizer, family)
        entry = SimpleNamespace(
            family=family, names=NAMES[family], choice_ids=ids, rows={}, acts={}, logits={}, labels={},
        )
        for split in ("train", "development", "final"):
            rows = calendar_rows(family, split)
            acts, logits = [], []
            for start in range(0, len(rows), BATCH_SIZE):
                encoded, positions = encode_batch(tokenizer, rows[start : start + BATCH_SIZE], device, learner)
                out, captured = learner.capture_residual_positions(model, boundaries, encoded, positions)
                acts.append(captured)
                logits.append(out[:, -1].float().cpu())
            entry.rows[split] = rows
            entry.acts[split] = t.cat(acts)
            entry.logits[split] = t.cat(logits)
            entry.labels[split] = t.tensor([row["start"] for row in rows])
        data[family] = entry
    return data


def model_runner(model, tokenizer, learner, rows: list[dict], choice_ids: t.Tensor, layer: int):
    """A function that runs the model on edited residuals at one block input: edited -> (calendar logits, top token ids)."""
    device = next(model.parameters()).device
    boundary = model.model.layers[layer] if layer < len(model.model.layers) else model.model.norm

    @t.inference_mode()
    def run(replacements: t.Tensor):
        logits, top = [], []
        for start in range(0, len(rows), BATCH_SIZE):
            encoded, positions = encode_batch(tokenizer, rows[start : start + BATCH_SIZE], device, learner)
            out = learner.forward_with_residual_replacement(
                model, boundary, encoded, positions, replacements[start : start + BATCH_SIZE]
            )
            last = out[:, -1].float()
            logits.append(last[:, choice_ids].cpu())
            top.append(last.argmax(-1).cpu())
        return t.cat(logits), t.cat(top)

    return run


def make_pairs(entry: SimpleNamespace, layer: int, shift: int, split: str = "final") -> SimpleNamespace:
    """Receivers, their counterfactual donors (start moved by `shift`) and the answers we ask for."""
    rows = entry.rows[split]
    period = len(entry.names)
    receivers = entry.acts[split][:, layer]
    donors = receivers[t.tensor(paired_donor_indices(rows, shift, period))]
    original = t.tensor([row["answer"] for row in rows])
    start = t.tensor([row["start"] for row in rows])
    return SimpleNamespace(
        receivers=receivers, donors=donors, original=original, desired=(original + shift) % period,
        calendar_ids=entry.choice_ids, start=start, donor_start=(start + shift) % period, period=period,
    )


def fit_probe(learner, acts: t.Tensor, labels: t.Tensor, period: int, components: int = 5) -> SimpleNamespace:
    """PCA to `components` directions, then a ridge probe from PCA coordinates to the circle (using your functions)."""
    mean, basis, variance = learner.fit_pca(acts, components)
    coordinates = learner.circular_coordinates(labels.to(acts.dtype), period)
    z_mean, weights, bias = learner.fit_ridge_coordinates((acts - mean) @ basis, coordinates)
    return SimpleNamespace(mean=mean, basis=basis, weights=weights, bias=bias - z_mean @ weights, variance=variance)


def make_edits(learner, probe: SimpleNamespace, donor_start: t.Tensor, period: int) -> dict:
    """The planned interventions as functions (receivers, donors) -> edited residuals, built from your edits."""
    target = learner.circular_coordinates(donor_start.float(), period)
    m, b, w, bias = probe.mean, probe.basis, probe.weights, probe.bias
    return {
        "baseline": lambda r, d: r,
        "mean_only": lambda r, d: m.expand_as(r),
        "pure_coordinate": lambda r, d: learner.replace_coordinates(r, m, b, w, bias, target),
        "centered_mean_ablated": lambda r, d: learner.mean_ablate_coordinates(m, b, w, bias, target),
        "author_raw_mean_ablated": lambda r, d: learner.author_raw_circle_replacement(m, b, w, target),
        "pca5_donor": lambda r, d: learner.replace_subspace(r, d, b),
        "full_donor": lambda r, d: d,
    }


# --- Geometry across layers ---------------------------------------------------------------------------------------------


def layer_sweep(data, learner, model, tokenizer) -> dict[str, list[dict]]:
    """At every residual boundary: decoding on the new templates, the circular-order test, and shifted-answer success on development prompts."""
    sweep = {}
    for family_index, (family, entry) in enumerate(data.items()):
        period = len(entry.names)
        final_target = learner.circular_coordinates(entry.labels["final"].float(), period)
        orders = t.stack([
            t.randperm(period, generator=t.Generator().manual_seed(2207 + family_index * 1000 + draw))
            for draw in range(ORDER_NULL_DRAWS)
        ])
        points = []
        for boundary in range(entry.acts["train"].shape[1]):
            train = entry.acts["train"][:, boundary]
            probe = fit_probe(learner, train, entry.labels["train"], period)
            predicted = (entry.acts["final"][:, boundary] - probe.mean) @ probe.basis @ probe.weights + probe.bias
            centroids = t.stack([train[entry.labels["train"].eq(i)].mean(0) for i in range(period)])
            observed, null, p_value = learner.cyclic_permutation_test((centroids - probe.mean) @ probe.basis[:, :2], orders)
            pairs = make_pairs(entry, boundary, SHIFT, "development")
            run = model_runner(model, tokenizer, learner, entry.rows["development"], entry.choice_ids, boundary)
            edits = make_edits(learner, probe, pairs.donor_start, period)
            random = t.randn(pairs.receivers.shape, generator=t.Generator().manual_seed(1101 + boundary))
            raw_change = edits["author_raw_mean_ablated"](pairs.receivers, pairs.donors) - pairs.receivers
            noise = random / random.norm(dim=-1, keepdim=True) * raw_change.norm(dim=-1, keepdim=True)
            edits["equal_norm_random_edit"] = lambda r, d, noise=noise: r + noise
            point = {
                "boundary": boundary,
                "r2": float(learner.coordinate_r2(final_target, predicted)),
                "angle_accuracy": float(learner.angular_predictions(predicted, period).eq(entry.labels["final"]).float().mean()),
                "order_agreement": float(observed), "order_null": null.tolist(), "order_p": float(p_value),
                "desired": {},
            }
            for name in ("pure_coordinate", "author_raw_mean_ablated", "full_donor", "mean_only", "equal_norm_random_edit"):
                point["desired"][name] = learner.intervention_success(edits[name], pairs, run)["desired"]
            points.append(point)
        sweep[family] = points
        print(family, "layer sweep done", flush=True)
    return sweep


def best_layer(points: list[dict]) -> int:
    """The development rule: most shifted answers from the paper's plane-plus-mean edit, earliest layer on ties."""
    return max(points, key=lambda p: (round(p["desired"]["author_raw_mean_ablated"], 6), -p["boundary"]))["boundary"]


# --- The signature comparison -------------------------------------------------------------------------------------------


def run_controls(data, learner, model, tokenizer, layers: dict[str, int] = LAYERS) -> pd.DataFrame:
    """Every planned intervention plus 32 draws of each random control, scored with your `intervention_success`."""
    records = []
    for family_index, (family, entry) in enumerate(data.items()):
        layer, period = layers[family], len(entry.names)
        pairs = make_pairs(entry, layer, SHIFT)
        run = model_runner(model, tokenizer, learner, entry.rows["final"], entry.choice_ids, layer)
        probe = fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
        edits = make_edits(learner, probe, pairs.donor_start, period)
        for name, edit in edits.items():
            records.append({"family": family, "condition": name, "draw": -1, **learner.intervention_success(edit, pairs, run)})
        raw_change = edits["author_raw_mean_ablated"](pairs.receivers, pairs.donors) - pairs.receivers
        train_labels = entry.labels["train"]
        for draw in range(NULL_DRAWS):
            seed = 2206 + family_index * 10000 + draw
            plane = t.linalg.qr(t.randn(pairs.receivers.shape[1], 2, generator=t.Generator().manual_seed(seed)), mode="reduced").Q
            noise = t.randn(pairs.receivers.shape, generator=t.Generator().manual_seed(seed + 1000))
            noise = noise / noise.norm(dim=-1, keepdim=True) * raw_change.norm(dim=-1, keepdim=True)
            order = t.randperm(period, generator=t.Generator().manual_seed(seed + 2000))
            permuted = fit_probe(learner, entry.acts["train"][:, layer], order[train_labels], period)
            permuted_target = learner.circular_coordinates(order[pairs.donor_start].float(), period)
            nulls = {
                "same_rank_random_donor_plane": lambda r, d, plane=plane: learner.replace_subspace(r, d, plane),
                "equal_norm_random_edit": lambda r, d, noise=noise: r + noise,
                "class_order_permuted_circular_probe": lambda r, d, p=permuted, y=permuted_target: learner.author_raw_circle_replacement(
                    probe.mean, probe.basis, p.weights, y
                ),
            }
            for name, edit in nulls.items():
                records.append({"family": family, "condition": name, "draw": draw, **learner.intervention_success(edit, pairs, run)})
        print(family, "controls done", flush=True)
    return pd.DataFrame(records)


def example_answers(data, learner, model, tokenizer, layers: dict[str, int] = LAYERS, count: int = 3) -> list[dict]:
    """The first `count` final prompts of each family under five conditions, with the actual winning token."""
    out = []
    conditions = ["baseline", "pure_coordinate", "author_raw_mean_ablated", "full_donor", "mean_only"]
    for family, entry in data.items():
        layer, period = layers[family], len(entry.names)
        pairs = make_pairs(entry, layer, SHIFT)
        probe = fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
        edits = make_edits(learner, probe, pairs.donor_start[:count], period)
        rows = entry.rows["final"][:count]
        run = model_runner(model, tokenizer, learner, rows, entry.choice_ids, layer)
        for name in conditions:
            logits, top = run(edits[name](pairs.receivers[:count], pairs.donors[:count]))
            for i, row in enumerate(rows):
                out.append({
                    "family": family, "prompt": row["prompt"], "answer": row["answer"], "condition": name,
                    "calendar_choice": int(logits[i].argmax()), "top_token": tokenizer.decode(int(top[i])),
                })
    return out


# --- Nonlinear views ----------------------------------------------------------------------------------------------------


def projection_sweep(data, learner, layers: dict[str, int] = LAYERS) -> list[dict]:
    """UMAP (fit on training points, transform new ones) and t-SNE (fit on all points) under 3 settings x 5 seeds.

    Every fit is repeated on independent noise of matching norms. Your functions score each picture.
    """
    import umap
    from sklearn.manifold import TSNE

    seeds, umap_settings = [0, 1, 2, 3, 4], [
        {"n_neighbors": 3, "min_dist": 0.0}, {"n_neighbors": 5, "min_dist": 0.1}, {"n_neighbors": 10, "min_dist": 0.3},
    ]
    records, references = [], {}
    for family_index, (family, entry) in enumerate(data.items()):
        layer = layers[family]
        real_train, real_final = entry.acts["train"][:, layer], entry.acts["final"][:, layer]
        y_train, y_final = entry.labels["train"], entry.labels["final"]
        actual = t.cat([real_train, real_final]) - real_train.mean(0)
        noise = t.randn(len(actual), actual.shape[-1], generator=t.Generator().manual_seed(3300 + family_index))
        noise = noise / noise.norm(dim=-1, keepdim=True) * actual.norm(dim=-1, keepdim=True)
        for control, train, final in [
            ("real", real_train, real_final), ("independent_noise", noise[: len(real_train)], noise[len(real_train) :]),
        ]:
            center, axes, _ = learner.fit_pca(train, min(20, len(train) - 1))
            train_in, final_in = ((train - center) @ axes).numpy(), ((final - center) @ axes).numpy()
            high = t.cat([train, final])
            for reducer in ("umap", "tsne"):
                settings = umap_settings if reducer == "umap" else [{"perplexity": p} for p in (5, 15, 30)]
                for setting_index, setting in enumerate(settings):
                    for seed in seeds:
                        if reducer == "umap":
                            method = umap.UMAP(
                                n_components=2, **setting, metric="euclidean", random_state=seed, transform_seed=seed, n_jobs=1
                            )
                            train_low = t.tensor(method.fit_transform(train_in), dtype=t.float32)
                            final_low = t.tensor(method.transform(final_in), dtype=t.float32)
                        else:
                            method = TSNE(
                                n_components=2, **setting, init="random", learning_rate="auto", max_iter=750,
                                random_state=seed, metric="euclidean", n_jobs=1,
                            )
                            low = t.tensor(method.fit_transform(np.concatenate([train_in, final_in])), dtype=t.float32)
                            train_low, final_low = low[: len(train)], low[len(train) :]
                        prediction = learner.knn_predictions(train_low, y_train, final_low, 3)
                        shuffle = t.randperm(len(y_train), generator=t.Generator().manual_seed(4400 + family_index * 100 + seed * 10 + setting_index))
                        shuffled = learner.knn_predictions(train_low, y_train[shuffle], final_low, 3)
                        trust, continuity = learner.neighborhood_scores(high, t.cat([train_low, final_low]), 5)
                        key = (family, control, reducer, setting_index)
                        references.setdefault(key, (train_low.clone(), final_low.clone()))
                        ref_train, ref_final = references[key]
                        source_mean, target_mean, rotation = learner.fit_procrustes(train_low, ref_train)
                        aligned = (final_low - source_mean) @ rotation + target_mean
                        error = float((aligned - ref_final).square().mean().sqrt() / ref_final.std().clamp_min(1e-8))
                        records.append({
                            "family": family, "control": control, "reducer": reducer, "setting_index": setting_index,
                            "seed": seed, "train_projection": train_low.tolist(), "final_projection": final_low.tolist(),
                            "knn_accuracy": float(prediction.eq(y_final).float().mean()),
                            "shuffled_label_accuracy": float(shuffled.eq(y_final).float().mean()),
                            "trustworthiness": float(trust), "continuity": float(continuity), "aligned_error": error,
                        })
                print(family, control, reducer, "done", flush=True)
    return records


def three_clusters(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three 50-dimensional Gaussian blobs: A and C loose (spread 1), B ten times tighter, C four times further from B than A is."""
    rng = np.random.default_rng(seed)
    centers = np.zeros((3, 50))
    centers[0, 0], centers[1, 0], centers[2, 0] = 0.0, 8.0, 40.0
    spread = np.array([1.0, 0.1, 1.0])
    x = np.concatenate([centers[i] + spread[i] * rng.normal(size=(100, 50)) for i in range(3)])
    return x, np.repeat(np.arange(3), 100)


def cluster_stats(points: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """The radius of cluster A over the radius of cluster B, and the gap(B, C) over the gap(A, B)."""
    centers = np.stack([points[labels == i].mean(0) for i in range(3)])
    radius = [np.linalg.norm(points[labels == i] - centers[i], axis=1).mean() for i in range(3)]
    return float(radius[0] / radius[1]), float(np.linalg.norm(centers[2] - centers[1]) / np.linalg.norm(centers[1] - centers[0]))


# --- The continuous sweep -----------------------------------------------------------------------------------------------


def angle_play(data, learner, model, tokenizer, layers: dict[str, int] = LAYERS) -> list[dict]:
    """Sweep requested angle and radius for the first final prompt of each family, with a matched random direction."""
    records = []
    for family_index, (family, entry) in enumerate(data.items()):
        layer, period = layers[family], len(entry.names)
        row = entry.rows["final"][0]
        probe = fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
        receiver = entry.acts["final"][0, layer]
        angles = t.arange(period * 8) * 2 * t.pi / (period * 8)
        radii = t.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
        radius_grid, angle_grid = t.meshgrid(radii, angles, indexing="ij")
        target = radius_grid.flatten()[:, None] * t.stack([angle_grid.flatten().cos(), angle_grid.flatten().sin()], -1)
        receivers = receiver.expand(len(target), -1)
        raw = learner.author_raw_circle_replacement(probe.mean, probe.basis, probe.weights, target)
        direction = t.randn(receiver.shape, generator=t.Generator().manual_seed(5500 + family_index))
        direction = direction / direction.norm()
        replacements = {
            "pure_coordinate": learner.replace_coordinates(receivers, probe.mean, probe.basis, probe.weights, probe.bias, target),
            "author_raw_mean_ablated": raw,
            "equal_norm_random_edit": receivers + (raw - receivers).norm(dim=-1, keepdim=True) * direction,
        }
        run_one = model_runner(model, tokenizer, learner, [row], entry.choice_ids, layer)
        shared = {}
        for name, value in [("baseline", receiver[None]), ("mean_only", probe.mean[None])]:
            _, top = run_one(value)
            shared[name] = tokenizer.decode(int(top[0]))
        run_grid = model_runner(model, tokenizer, learner, [row] * len(target), entry.choice_ids, layer)
        for condition, value in replacements.items():
            logits, _ = run_grid(value)
            records.append({
                "family": family, "condition": condition, "radii": radii.tolist(), "angles": angles.tolist(),
                "shared": shared, "answers": logits.argmax(-1).tolist(),
            })
        print(family, "angle sweep done", flush=True)
    return records


# --- Plots --------------------------------------------------------------------------------------------------------------


def plot_projections(data, learner, layers: dict[str, int] = LAYERS) -> None:
    """New templates projected with the training PCA (left) and with the supervised circular probe (right)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for row, (family, entry) in enumerate(data.items()):
        period, layer = len(entry.names), layers[family]
        probe = fit_probe(learner, entry.acts["train"][:, layer], entry.labels["train"], period)
        views = {}
        for split in ("train", "final"):
            z = (entry.acts[split][:, layer] - probe.mean) @ probe.basis
            views[split] = (z[:, :2].numpy(), (z @ probe.weights + probe.bias).numpy())
        cmap = plt.get_cmap("tab20", period)
        for col, title in enumerate(["Unsupervised training PCA", "Supervised circular probe"]):
            ax = axes[row, col]
            for split, marker, size, alpha in (("final", "x", 12, 0.18), ("train", "o", 30, 1.0)):
                ax.scatter(
                    views[split][col][:, 0], views[split][col][:, 1], c=entry.labels[split], cmap=cmap, vmin=0, vmax=period - 1,
                    marker=marker, s=size, alpha=alpha, edgecolor="black" if split == "train" else None, linewidth=0.4,
                    label="New templates" if split == "final" else "Training prompts",
                )
            for i, name in enumerate(SHORT[family]):
                ax.annotate(name, views["train"][col][entry.labels["train"].numpy() == i].mean(0), xytext=(4, 4), textcoords="offset points", fontsize=8)
            ax.set(title=f"{family.title()} | {title}", xlabel="Component 1" if col == 0 else "Predicted cosine",
                   ylabel="Component 2" if col == 0 else "Predicted sine")
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend(fontsize=8)
    fig.suptitle("Labels are added after PCA; fitting a circular probe does not by itself discover a circle")
    plt.show()


def plot_layer_sweep(sweep: dict[str, list[dict]], layers: dict[str, int] = LAYERS) -> None:
    """Decoding, the circular-order test and shifted-answer success at every residual boundary."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for row, (family, points) in enumerate(sweep.items()):
        x = [p["boundary"] for p in points]
        axes[row, 0].plot(x, [p["r2"] for p in points], color="#37688c", label="New-template coordinate R²")
        axes[row, 0].axhline(0, color="#777", linestyle=":", label="Mean-coordinate predictor")
        axes[row, 0].set(ylabel=f"{family.title()} | coordinate R²", xlabel="Residual boundary")
        axes[row, 1].plot(x, [p["order_agreement"] for p in points], color="#37688c", label="Chronological order")
        axes[row, 1].plot(x, [np.quantile(p["order_null"], 0.95) for p in points], color="#a38871", linestyle="--", label="512-permutation 95th percentile")
        axes[row, 1].set(ylabel="PCA distance-order correlation", xlabel="Residual boundary")
        for name in ["pure_coordinate", "author_raw_mean_ablated", "full_donor", "mean_only", "equal_norm_random_edit"]:
            axes[row, 2].plot(x, [p["desired"][name] for p in points], label=LABELS[name], color=COLORS[name])
        axes[row, 2].set(ylabel="Development shifted-answer rate", xlabel="Residual boundary", ylim=(-0.03, 1.03))
        for ax in axes[row]:
            ax.axvline(layers[family], color="#444", linestyle=":", alpha=0.5)
            ax.legend(fontsize=7)
    fig.suptitle("Decodable information can remain after the last causal use of this token (dotted: the layer we use)")
    plt.show()


def plot_signature(summary: pd.DataFrame, decoding: dict[str, float]) -> None:
    """Decoding next to the desired-answer rate of every edit, with the random controls on the same axes."""
    planned = ["baseline", "mean_only", "pure_coordinate", "centered_mean_ablated", "author_raw_mean_ablated", "pca5_donor", "full_donor"]
    nulls = ["same_rank_random_donor_plane", "equal_norm_random_edit", "class_order_permuted_circular_probe"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    for ax, family in zip(axes, NAMES):
        frame = summary[summary.family.eq(family)]
        ax.bar(0, decoding[family], color=COLORS["decoding"])
        for i, name in enumerate(planned, start=1):
            ax.bar(i, float(frame[frame.condition.eq(name) & frame.draw.eq(-1)].desired.iloc[0]), color=COLORS[name])
        for i, name in enumerate(nulls, start=len(planned) + 1):
            values = frame[frame.condition.eq(name)].desired.to_numpy()
            ax.scatter(i + np.linspace(-0.15, 0.15, len(values)), values, color=COLORS[name], s=15, alpha=0.65)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color="black", linewidth=1)
        labels = ["Decoding\n(angle, new templates)"] + [LABELS[n] for n in planned + nulls]
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
        ax.set(ylabel="Share of prompts", ylim=(-0.03, 1.03), title=f"{family.title()}: decodes strongly, intervenes weakly")
    fig.suptitle("Left bar: how well the circle decodes. Other bars: how often an edit gives the requested answer (+2 shift). Dots: 32 random draws each")
    plt.show()


def plot_examples(examples: list[dict], data) -> None:
    """The first three final prompts of each family under five conditions, errors included."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), constrained_layout=True)
    for ax, family in zip(axes, NAMES):
        ax.axis("off")
        names, y = NAMES[family], 1.0
        for source in data[family].rows["final"][:3]:
            group = [e for e in examples if e["family"] == family and e["prompt"] == source["prompt"]]
            ax.text(0, y, source["prompt"], transform=ax.transAxes, va="top", fontsize=10, fontweight="bold")
            y -= 0.07
            desired = names[(source["answer"] + SHIFT) % len(names)]
            ax.text(0, y, f"Original answer: {names[source['answer']]} | desired answer after the edit: {desired}", transform=ax.transAxes, va="top", fontsize=9)
            y -= 0.05
            for item in group:
                text = f"{LABELS[item['condition']]:26s}  top token: {item['top_token']!r:14s}  calendar choice: {names[item['calendar_choice']]}"
                ax.text(0.015, y, text, transform=ax.transAxes, va="top", fontsize=8.7, fontfamily="monospace", color=COLORS[item["condition"]])
                y -= 0.035
            y -= 0.025
        ax.set_title(f"{family.title()}: the first three new prompts, including every error", loc="left", pad=10)
    plt.show()


def plot_projection_sweep(records: list[dict]) -> None:
    """3-NN accuracy, trustworthiness, continuity and alignment error for every UMAP and t-SNE fit, real data against noise."""
    frame = pd.DataFrame(records)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    metrics = [("knn_accuracy", "Final 3-NN accuracy"), ("trustworthiness", "Trustworthiness, k=5"), ("continuity", "Continuity, k=5"), ("aligned_error", "Aligned error to seed 0")]
    for row, family in enumerate(NAMES):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for group, (reducer, control) in enumerate([("umap", "real"), ("umap", "independent_noise"), ("tsne", "real"), ("tsne", "independent_noise")]):
                subset = frame[frame.family.eq(family) & frame.reducer.eq(reducer) & frame.control.eq(control)]
                for setting in range(3):
                    points = subset[subset.setting_index.eq(setting)]
                    xs = group + (setting - 1) * 0.18 + np.linspace(-0.04, 0.04, len(points))
                    ax.scatter(xs, points[metric], s=25, color=["#37688c", "#b64e32", "#438579"][setting], alpha=0.7, label=f"Setting {setting + 1}" if group == 0 else None)
                    if col == 0:
                        ax.scatter(xs, points.shuffled_label_accuracy, s=16, marker="x", color="#333", alpha=0.55, label="Shuffled training labels" if group == 0 and setting == 0 else None)
                ax.plot([group - 0.3, group + 0.3], [subset[metric].mean()] * 2, color="black", linewidth=1)
            ax.set_xticks(range(4), ["UMAP\nreal", "UMAP\nnoise", "t-SNE\nreal", "t-SNE\nnoise"], fontsize=8)
            ax.set(title=f"{family.title()} | {label}")
            if col < 3:
                ax.set_ylim(-0.03, 1.03)
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Five seeds, three settings | UMAP transforms new points; t-SNE fits them jointly")
    plt.show()


def plot_projection_gallery(records: list[dict], data, seed: int = 0, setting_index: int = 1) -> None:
    """The pictures behind the numbers: one seed and setting, real data and noise, UMAP and t-SNE."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for row, family in enumerate(NAMES):
        entry, period = data[family], len(NAMES[family])
        for col, (reducer, control) in enumerate([("umap", "real"), ("umap", "independent_noise"), ("tsne", "real"), ("tsne", "independent_noise")]):
            record = next(r for r in records if (r["family"], r["control"], r["reducer"], r["seed"], r["setting_index"]) == (family, control, reducer, seed, setting_index))
            train, final = np.array(record["train_projection"]), np.array(record["final_projection"])
            cmap, ax = plt.get_cmap("tab20", period), axes[row, col]
            ax.scatter(final[:, 0], final[:, 1], c=entry.labels["final"].numpy(), cmap=cmap, vmin=0, vmax=period - 1, s=10, alpha=0.3, marker="x")
            ax.scatter(train[:, 0], train[:, 1], c=entry.labels["train"].numpy(), cmap=cmap, vmin=0, vmax=period - 1, s=25, edgecolor="black", linewidth=0.4)
            ax.set(
                title=f"{family.title()} | {reducer.upper()} | {control.replace('_', ' ')}\n3-NN {record['knn_accuracy']:.2f}; shuffled {record['shuffled_label_accuracy']:.2f}",
                xlabel="Embedding coordinate 1", ylabel="Embedding coordinate 2",
            )
            ax.set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"Seed {seed}, setting {setting_index + 1}: independent noise can also make an attractive picture")
    plt.show()


def plot_angle_play(records: list[dict]) -> None:
    """Which calendar word wins as we turn the requested angle (x) and radius (y)."""
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for row, family in enumerate(NAMES):
        names = SHORT[family]
        count = len(names)
        cmap = ListedColormap(plt.get_cmap("tab20", count)(range(count)))
        norm = BoundaryNorm(np.arange(count + 1) - 0.5, count)
        for col, condition in enumerate(["pure_coordinate", "author_raw_mean_ablated", "equal_norm_random_edit"]):
            record = next(r for r in records if r["family"] == family and r["condition"] == condition)
            matrix = np.array(record["answers"]).reshape(len(record["radii"]), -1)
            ax = axes[row, col]
            image = ax.imshow(matrix, aspect="auto", origin="lower", cmap=cmap, norm=norm)
            ax.grid(False)
            ax.set(xticks=np.arange(count) * len(record["angles"]) / count, yticks=range(len(record["radii"])),
                   ylabel="Requested radius", xlabel="Requested input calendar coordinate")
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(record["radii"])
            one = record["radii"].index(1.0)
            ax.axhline(one - 0.5, color="black", linestyle=":", linewidth=0.8)
            ax.axhline(one + 0.5, color="black", linestyle=":", linewidth=0.8)
            ax.set_title(f"{family.title()} | {LABELS[condition]}\nOriginal top token: {record['shared']['baseline']!r}; mean only: {record['shared']['mean_only']!r}", fontsize=10, pad=10)
        fig.colorbar(image, ax=axes[row], ticks=range(count), shrink=0.8, label="Calendar word that wins").ax.set_yticklabels(names)
    fig.suptitle("Turn a continuous coordinate and read the answer | first new prompt, offset +1; dotted row: the unit circle")
    plt.show()


def plot_quiz_runs(q1, q2: dict, q3: dict, q4: dict, q5: dict) -> None:
    """One panel per quiz question: the runs that make the key."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), constrained_layout=True)
    axes[0].bar(range(len(q1)), q1, color="#37688c")
    axes[0].set(title="Q1: exact-model logits at 155°", xlabel="Class (0 = Monday)", ylabel="Answer logit")
    for ax, values, title, ylabel in [
        (axes[1], q2, "Q2: distance agreement", "Correlation with chronological distances"),
        (axes[2], q3, "Q3: t-SNE trustworthiness on noise", "Trustworthiness (k=5)"),
    ]:
        ax.bar(range(len(values)), list(values.values()), color="#b64e32")
        ax.set_xticks(range(len(values)), list(values.keys()), rotation=30, ha="right", fontsize=8)
        ax.set(title=title, ylabel=ylabel)
    width = 0.38
    for offset, (label, values) in enumerate(q4.items()):
        axes[3].bar(np.arange(3) + (offset - 0.5) * width, values, width, label=label)
    axes[3].set_xticks(range(3), ["pure\ncoordinate", "paper's plane\n+ mean", "full\ndonor"], fontsize=8)
    axes[3].set(title="Q4: weekday, requested answer", ylabel="Share of prompts", ylim=(0, 1))
    axes[3].legend(fontsize=8)
    axes[4].bar(range(len(q5)), list(q5.values()), color="#438579")
    axes[4].set_xticks(range(len(q5)), list(q5.keys()))
    axes[4].set(title="Q5: month, paper's plane + mean", ylabel="Share of prompts", ylim=(0, 1))
    plt.show()
