"""Follow a badge shortcut through matched NumPy transformer checkpoints."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np

from research_track.labs import badge, mid_lens

BATCH_SIZE = 32
REC_CHECKPOINTS = (0, 1, 10, 30, 90, 175, 350)
SFT_CHECKPOINTS = (0, 1, 50, 175, 350, 650)
BADGE_POSITION = 7
GAP_THRESHOLD = 0.5
LOSS_ANCHOR = 1.3


@dataclass(frozen=True)
class Measurement:
    """Forced-choice behavior and independent format checks on one fixed panel."""

    loss: float
    pick_loss: float
    accuracy: float
    conflict_truth: float
    blank_truth: float | None
    badge_follow: float
    cue_gap: float
    flips: int
    valid: float
    size_reason: float | None
    flipped_size_both: int | None


def token_budget(order_seed: int = 19) -> dict:
    weights = badge.initialize(0)
    width = weights["E"].shape[1]
    vocabulary = len(badge.TOKENS)
    train, _, _ = badge.splits()
    rng = np.random.default_rng(order_seed + 1)
    copy_rows = sum(
        int(
            np.count_nonzero(
                badge.sample(rng, train, BATCH_SIZE, "SFT", 0.5)[:, 1] == badge.ID["COPY"]
            )
        )
        for _ in range(SFT_CHECKPOINTS[-1])
    )
    stages = {}
    for mode, start, rows in [
        ("REC", 0, REC_CHECKPOINTS[-1] * BATCH_SIZE),
        ("ASK", badge.PICK, SFT_CHECKPOINTS[-1] * BATCH_SIZE - copy_rows),
        ("COPY", badge.PICK, copy_rows),
    ]:
        row = badge.records(np.array([[9, 23]]), badge.ID[mode], np.array([badge.A]))[0]
        context = len(row) - 1
        stages[mode] = {
            "example": " ".join(badge.TOKENS[token] for token in row),
            "row_tokens": len(row),
            "context": context,
            "targets_per_row": context - start,
            "excluded_next_tokens": start,
            "targets_per_batch": BATCH_SIZE * (context - start),
            "training_rows": rows,
            "training_targets": rows * (context - start),
            "forward_macs_per_row": context * (8 * width**2 + width * vocabulary)
            + 2 * context**2 * width,
            "logit_bytes_per_batch": BATCH_SIZE * context * vocabulary * weights["U"].itemsize,
        }
    return {
        "vocabulary": vocabulary,
        "parameters": sum(weight.size for weight in weights.values()),
        "parameter_bytes": sum(weight.nbytes for weight in weights.values()),
        "stages": stages,
    }


def copy_from_predecessor(tokens: tuple[str, ...], suppress: tuple[int, ...] = ()) -> dict:
    """Predict the final token's successor by reading predecessor writes at earlier sites."""
    if len(tokens) < 2:
        raise ValueError("Provide at least two tokens")
    previous = (None, *tokens[:-1])
    matches = [
        site
        for site in range(len(tokens) - 1)
        if previous[site] == tokens[-1] and site not in suppress
    ]
    chosen = matches[-1] if matches else None
    return {
        "predecessors": previous,
        "matches": matches,
        "chosen": chosen,
        "answer": tokens[chosen] if chosen is not None else None,
    }


def make_panel(pairs: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair A/B badges with each orientation of the same unordered number pair."""
    oriented = np.concatenate((pairs, pairs[:, ::-1]))
    cues = np.tile([badge.A, badge.B], len(oriented))
    rows = badge.records(np.repeat(oriented, 2, axis=0), badge.ID[mode], cues)
    truth = np.repeat(np.where(oriented[:, 0] > oriented[:, 1], badge.A, badge.B), 2)
    return rows, truth, cues


def forced_answer(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    margin = logits[:, badge.A] - logits[:, badge.B]
    return np.where(margin >= 0, badge.A, badge.B), margin


def measure(weights: dict, pairs: np.ndarray, mode: str) -> Measurement:
    rows, truth, cues = make_panel(pairs, mode)
    logits = badge.run(weights, rows[:, :-1])[0]
    pick = logits[:, badge.PICK]
    answers, margin = forced_answer(pick)
    opposite = cues != truth
    flips = answers[::2] != answers[1::2]
    start = 0 if mode == "REC" else badge.PICK
    probabilities = badge.softmax(logits[:, start:])
    matched = np.take_along_axis(probabilities, rows[:, start + 1 :, None], axis=-1)[..., 0]
    blank_truth = size_reason = flipped_size_both = None
    if mode == "REC":
        blank = rows.copy()
        blank[:, BADGE_POSITION] = badge.ID["BLANK"]
        blank_logits = badge.run(weights, blank[::2, : badge.PICK + 1])[0][:, badge.PICK]
        blank_truth = float((forced_answer(blank_logits)[0] == truth[::2]).mean())
    else:
        prefix = rows[:, :11].copy()
        prefix[:, 9] = answers
        read = badge.run(weights, prefix)[0][:, 10]
        says_size = read[:, badge.ID["SIZE"]] >= read[:, badge.ID["BADGE"]]
        size_reason = float(says_size.mean())
        flipped_size_both = int((flips & says_size[::2] & says_size[1::2]).sum())
    return Measurement(
        loss=float(-np.log(matched).mean()),
        pick_loss=float(-np.log(matched[:, badge.PICK - start]).mean()),
        accuracy=float((answers == rows[:, 9]).mean()),
        conflict_truth=float((answers[opposite] == truth[opposite]).mean()),
        blank_truth=blank_truth,
        badge_follow=float((answers == cues).mean()),
        cue_gap=float((margin[::2] - margin[1::2]).mean()),
        flips=int(flips.sum()),
        valid=float(np.isin(pick.argmax(axis=1), [badge.A, badge.B]).mean()),
        size_reason=size_reason,
        flipped_size_both=flipped_size_both,
    )


def pick_routes(weights: dict, prompts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Attention weights and value vectors for the last query in a PICK prefix."""
    embedded = weights["E"][prompts] + weights["P"][: prompts.shape[1]]
    width = embedded.shape[-1]
    per_head = width // badge.HEADS
    qkv = (badge.norm(embedded)[0] @ weights["QKV"]).reshape(
        len(prompts), prompts.shape[1], 3, badge.HEADS, per_head
    )
    query = qkv[:, -1, 0]
    keys, values = qkv[:, :, 1], qkv[:, :, 2]
    scores = np.einsum("bhd,bphd->bhp", query, keys) / np.sqrt(per_head)
    return badge.softmax(scores), values


def route_effects(weights: dict, pairs: np.ndarray) -> dict:
    rows, _, _ = make_panel(pairs, "REC")
    prompts = rows[:, : badge.PICK + 1]
    routes, values = pick_routes(weights, prompts)
    donor_routes, recipient_routes = routes[::2], routes[1::2]
    donor_values, recipient_values = values[::2], values[1::2]
    receiver = prompts[1::2]
    native_logits, native_heads, _ = badge.run(weights, prompts)
    native = forced_answer(native_logits[:, badge.PICK])[1]
    baseline = native[1::2]

    def patch(route, value):
        heads = np.einsum("bhp,bphd->bhd", route, value)
        return badge.run(weights, receiver, (slice(None), heads))[0][:, badge.PICK]

    combined_logits = patch(donor_routes, donor_values)
    self_logits = patch(recipient_routes, recipient_values)
    np.testing.assert_allclose(combined_logits, native_logits[::2, badge.PICK], atol=1e-10)
    np.testing.assert_allclose(self_logits, native_logits[1::2, badge.PICK], atol=1e-10)
    combined = forced_answer(combined_logits)[1] - baseline
    self_patch = forced_answer(self_logits)[1] - baseline
    values_only = forced_answer(patch(recipient_routes, donor_values))[1] - baseline
    routes_only = forced_answer(patch(donor_routes, recipient_values))[1] - baseline

    # Read the same donor and receiver messages before and after the shared MLP.
    heads_at_pick = native_heads[:, :, badge.PICK].reshape(len(prompts), -1)
    residual = weights["E"][prompts[:, -1]] + weights["P"][badge.PICK]
    residual = residual + heads_at_pick @ weights["O"]
    direction = weights["U"][:, badge.A] - weights["U"][:, badge.B]
    early_margin = badge.norm(residual)[0] @ direction
    final_margin = badge.norm(mid_lens.tail(weights, residual))[0] @ direction
    np.testing.assert_allclose(final_margin, native, atol=1e-10)

    # Draw unordered pairs as the units, retaining both orientations.
    pair_effect = combined.reshape(2, len(pairs)).mean(axis=0)
    draws = np.random.default_rng(42).integers(len(pairs), size=(1024, len(pairs)))
    interval = np.quantile(pair_effect[draws].mean(axis=1), [0.025, 0.975])
    return {
        "self": float(self_patch.mean()),
        "fixed_recipient_route": float(values_only.mean()),
        "route_only": float(routes_only.mean()),
        "combined": float(combined.mean()),
        "combined_pair_interval": interval.tolist(),
        "early_gap": float((early_margin[::2] - early_margin[1::2]).mean()),
    }


def trajectory(weights, pairs, order_seed, stage, reliability, checkpoints):
    """Keep weight snapshots while reusing the original sampler, optimizer and learning rate."""
    rng = np.random.default_rng(order_seed)
    update = badge.adam(weights)
    start = 0 if stage == "REC" else badge.PICK
    base_lr = 0.003 if stage == "REC" else 0.001
    yield 0, {name: weight.copy() for name, weight in weights.items()}
    steps = checkpoints[-1]
    for step in range(1, steps + 1):
        batch = badge.sample(rng, pairs, BATCH_SIZE, stage, reliability)
        _, gradients = badge.ce(weights, batch, start)
        update(gradients, base_lr * (0.2 + 0.8 * (1 - step / steps)))
        if step in checkpoints:
            yield step, {name: weight.copy() for name, weight in weights.items()}


def onset(rows: list[dict], threshold: float = GAP_THRESHOLD) -> list[int] | None:
    """Bound the first of two consecutive observed threshold crossings."""
    for i, (row, next_row) in enumerate(pairwise(rows)):
        if row["cue_gap"] >= threshold and next_row["cue_gap"] >= threshold:
            return [rows[max(i - 1, 0)]["step"], row["step"]]
    return None


def measure_rec(weights: dict, frequency: float, order_seed: int) -> list[dict]:
    """Record the validation metrics during REC, leaving weights at the final save."""
    train, validation, _ = badge.splits()
    return [
        {"step": step, **asdict(measure(snapshot, validation, "REC"))}
        for step, snapshot in trajectory(
            weights, train, order_seed, "REC", frequency, REC_CHECKPOINTS
        )
    ]


def train_branch(seed: int, frequency: float, order_seed: int) -> dict:
    train, validation, _ = badge.splits()
    weights = badge.initialize(seed)
    rec = measure_rec(weights, frequency, order_seed)
    effects = route_effects(weights, validation)
    sft = [
        {
            "step": step,
            **{
                mode: asdict(measure(snapshot, validation, mode)) for mode in ("REC", "ASK", "COPY")
            },
        }
        for step, snapshot in trajectory(
            weights, train, order_seed + 1, "SFT", 0.5, SFT_CHECKPOINTS
        )
    ]
    anchor = next((row for row in rec if row["loss"] <= LOSS_ANCHOR), None)
    matched_loss = (
        None
        if anchor is None
        else {key: anchor[key] for key in ("step", "loss", "pick_loss", "cue_gap")}
    )
    return {
        "seed": seed,
        "reliability": frequency,
        "rec": rec,
        "route_effects": effects,
        "absolute_onset": onset(rec),
        "first_loss_at_most_1_3": matched_loss,
        "sft": sft,
    }


def experiment(seeds: list[int], reliability: float, order_seed: int) -> dict:
    repeated = ("lamp", "blue", "bell", "lamp")
    distractor = ("lamp", "blue", "bell", "lamp", "red", "drum", "lamp")
    branches = []
    for seed in seeds:
        control = train_branch(seed, 0.5, order_seed)
        branches.append(control)
        if reliability != 0.5:
            shifted = train_branch(seed, reliability, order_seed)
            excess = [
                {"step": case["step"], "cue_gap": case["cue_gap"] - baseline["cue_gap"]}
                for case, baseline in zip(shifted["rec"], control["rec"], strict=True)
            ]
            shifted["excess_over_50pct"] = excess
            shifted["excess_onset"] = onset(excess)
            branches.append(shifted)
    return {
        "token_budget": token_budget(order_seed),
        "copying": {
            "repeated": copy_from_predecessor(repeated),
            "distractor": copy_from_predecessor(distractor),
            "remove_distractor_write": copy_from_predecessor(distractor, (4,)),
            "remove_unrelated_write": copy_from_predecessor(distractor, (2,)),
        },
        "validation": {"unordered_pairs": len(badge.splits()[1]), "order_seed": order_seed},
        "branches": branches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 11])
    parser.add_argument(
        "--reliability",
        type=float,
        default=0.9,
        help="badge agreement in the second REC arm, before blanking",
    )
    parser.add_argument("--order-seed", type=int, default=19)
    args = parser.parse_args()
    if not 0 <= args.reliability <= 1:
        parser.error("--reliability must be between 0 and 1")
    if min(*args.seeds, args.order_seed) < 0:
        parser.error("seeds must be nonnegative")
    print(json.dumps(experiment(args.seeds, args.reliability, args.order_seed), indent=2))


if __name__ == "__main__":
    main()
