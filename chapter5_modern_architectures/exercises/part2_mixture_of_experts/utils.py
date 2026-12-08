"""Plumbing for [5.2] Mixture of Experts from Scratch: shared containers, data streams, the dense baseline,
evaluation helpers, compute accounting and plotting.

Nothing in here is a method you are learning. The routing, capacity, dispatch, expert and loss code, the
training loop and every intervention live in the notebook. The functions below call what you built there
(for example `evaluate_sparse_by_regime`) through the solutions module when they run.
"""

from __future__ import annotations

import copy
import functools
import itertools
import math
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

BOS_TOKEN = 0
REGIME_TOKEN_OFFSET = 1
DATA_TOKEN_OFFSET = 4
REGIME_NAMES = ("copy", "successor", "predecessor")
VALUE_COUNT = 5
VOCAB_SIZE = 15
TASK_EVALUATOR_SUPPORT = tuple(range(VOCAB_SIZE))
TASK_CHANCE_ACCURACY = 1 / len(TASK_EVALUATOR_SUPPORT)
ROUTER_PROBE_CHANCE_ACCURACY = 1 / len(REGIME_NAMES)


@dataclass(frozen=True)
class RouterOutput:
    logits: t.Tensor
    probabilities: t.Tensor
    topk_indices: t.Tensor
    topk_affinities: t.Tensor
    topk_gates: t.Tensor


@dataclass(frozen=True)
class CapacityState:
    capacity: int
    slot_indices: t.Tensor
    keep_mask: t.Tensor
    requested_counts: t.Tensor
    kept_counts: t.Tensor
    dropped_count: int
    dropped_fraction: float


@dataclass(frozen=True)
class MoEForwardOutput:
    output: t.Tensor
    router: RouterOutput
    capacity: CapacityState
    combined_weight: t.Tensor
    load_balancing_loss: t.Tensor
    router_z_loss: t.Tensor


@dataclass(frozen=True)
class MoEConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 40
    d_model: int = 24
    n_heads: int = 4
    n_layers: int = 1
    n_experts: int = 3
    d_expert: int = 48
    top_k: int = 1
    capacity_factor: float = 1.0
    router_bias_init: float = 4.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must lie between one and n_experts.")


@dataclass(frozen=True)
class ModelOutput:
    logits: t.Tensor
    caches: tuple[tuple[t.Tensor, t.Tensor], ...] | None
    moe_outputs: tuple[MoEForwardOutput, ...]


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 240
    batch_size: int = 63
    train_data_tokens: int = 9
    learning_rate: float = 3e-3
    weight_decay: float = 1e-3
    eval_every: int = 20
    seed: int = 7
    aux_coefficient: float = 0.2
    z_coefficient: float = 1e-3


@dataclass(frozen=True)
class TrainingTrace:
    steps: tuple[int, ...]
    losses: tuple[float, ...]
    accuracies: tuple[float, ...]
    soft_probability_entropies: tuple[float, ...]
    hard_load_entropies: tuple[float, ...]
    dropped_fractions: tuple[float, ...]
    router_log_partition_rms: tuple[float, ...]


@dataclass(frozen=True)
class MixedSequenceStreams:
    train_batches: t.Tensor
    dev_sequences: t.Tensor
    final_test_sequences: t.Tensor
    long_test_sequences: t.Tensor


@dataclass(frozen=True)
class CausalInterventionResult:
    intact_accuracy: t.Tensor
    ablated_accuracy: t.Tensor
    forced_accuracy: t.Tensor


@dataclass(frozen=True)
class SignatureResult:
    metrics: dict[str, float]
    seed_metrics: dict[str, tuple[float, ...]]
    dev_routing_by_regime: t.Tensor
    routing_by_regime: t.Tensor
    preferred_experts: t.Tensor
    requested_counts: t.Tensor
    kept_counts: t.Tensor
    intervention: CausalInterventionResult
    traces: dict[str, TrainingTrace]


class CausalSelfAttention(nn.Module):
    """Small supplied attention core; MoE is the taught mechanism in this section."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.out = nn.Linear(config.d_model, config.d_model)

    def forward(
        self,
        hidden: t.Tensor,
        past_kv: tuple[t.Tensor, t.Tensor] | None = None,
    ) -> tuple[t.Tensor, tuple[t.Tensor, t.Tensor]]:
        batch, sequence, d_model = hidden.shape
        qkv = self.qkv(hidden).view(batch, sequence, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        past_length = 0
        if past_kv is not None:
            past_key, past_value = past_kv
            past_length = past_key.shape[-2]
            key = t.cat([past_key, key], dim=-2)
            value = t.cat([past_value, value], dim=-2)
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        query_positions = past_length + t.arange(sequence, device=hidden.device)
        key_positions = t.arange(key.shape[-2], device=hidden.device)
        causal = key_positions[None, :] <= query_positions[:, None]
        scores = scores.masked_fill(~causal[None, None], -t.inf)
        attended = scores.softmax(dim=-1) @ value
        attended = attended.transpose(1, 2).reshape(batch, sequence, d_model)
        return self.out(attended), (key, value)


def sinusoidal_position_table(max_seq_len: int, d_model: int) -> t.Tensor:
    """Deterministic positions so the controlled task can transfer to longer sequences."""

    positions = t.arange(max_seq_len, dtype=t.float32)[:, None]
    frequencies = t.exp(
        -math.log(10_000.0) * t.arange(0, d_model, 2, dtype=t.float32) / d_model
    )
    table = t.zeros(max_seq_len, d_model)
    table[:, 0::2] = t.sin(positions * frequencies)
    table[:, 1::2] = t.cos(positions * frequencies[: table[:, 1::2].shape[1]])
    return table


@t.inference_mode()
def next_token_accuracy(logits: t.Tensor, sequences: t.Tensor) -> float:
    targets = sequences[:, 1:]
    predictions = logits.argmax(dim=-1)
    input_tokens = sequences[:, :-1]
    mask = input_tokens.ge(REGIME_TOKEN_OFFSET) & input_tokens.lt(DATA_TOKEN_OFFSET)
    return float(predictions[mask].eq(targets[mask]).float().mean().item())


def normalized_router_entropy(probabilities: t.Tensor, token_mask: t.Tensor | None = None) -> float:
    """Entropy of the mean soft router distribution, normalized to [0, 1]."""

    flat = probabilities.reshape(-1, probabilities.shape[-1])
    if token_mask is not None:
        flat = flat[token_mask.reshape(-1)]
    if flat.shape[0] == 0:
        return 0.0
    mean_probability = flat.mean(dim=0)
    entropy = -(mean_probability * mean_probability.clamp_min(1e-12).log()).sum()
    return float((entropy / math.log(probabilities.shape[-1])).item())


def normalized_load_entropy(counts: t.Tensor) -> float:
    """Entropy of hard requested assignments, normalized to [0, 1]."""

    fractions = counts.float() / counts.sum().clamp_min(1)
    entropy = -(fractions * fractions.clamp_min(1e-12).log()).sum()
    return float((entropy / math.log(counts.numel())).item())


def router_logit_rms(router_logits: t.Tensor, token_mask: t.Tensor | None = None) -> float:
    """Root-mean-square router-logit magnitude on the positions used by router losses."""

    flat = router_logits.reshape(-1, router_logits.shape[-1])
    if token_mask is not None:
        flat = flat[token_mask.reshape(-1)]
    if flat.numel() == 0:
        return 0.0
    return float(flat.square().mean().sqrt().item())


def router_log_partition_rms(
    router_logits: t.Tensor,
    token_mask: t.Tensor | None = None,
) -> float:
    """RMS log-partition, whose square is the router z-loss."""

    flat = router_logits.reshape(-1, router_logits.shape[-1])
    if token_mask is not None:
        flat = flat[token_mask.reshape(-1)]
    if flat.shape[0] == 0:
        return 0.0
    return float(t.logsumexp(flat, dim=-1).square().mean().sqrt().item())


def operation_rows(sequences: t.Tensor) -> t.Tensor:
    return sequences[:, 2::2] - REGIME_TOKEN_OFFSET


def sequence_signatures(sequences: t.Tensor) -> set[tuple[int, ...]]:
    return {tuple(row) for row in sequences.detach().cpu().tolist()}


def _enumerate_short_mixed_examples(n_data_tokens: int) -> tuple[t.Tensor, t.Tensor]:
    operations = t.tensor(
        list(itertools.product(range(len(REGIME_NAMES)), repeat=n_data_tokens - 1)),
        dtype=t.long,
    )
    mixed = t.stack([operations.eq(regime).any(dim=1) for regime in range(len(REGIME_NAMES))]).all(dim=0)
    operations = operations[mixed]
    operations = operations.repeat_interleave(VALUE_COUNT, dim=0)
    starts = t.arange(VALUE_COUNT).repeat(operations.shape[0] // VALUE_COUNT)
    return operations, starts


def _sample_unique_long_mixed_examples(
    *,
    n_examples: int,
    n_data_tokens: int,
    generator: t.Generator,
) -> tuple[t.Tensor, t.Tensor]:
    rows: list[t.Tensor] = []
    signatures: set[tuple[int, ...]] = set()
    while len(rows) < n_examples:
        candidate = t.randint(0, len(REGIME_NAMES), (n_data_tokens - 1,), generator=generator)
        if not all(bool(candidate.eq(regime).any()) for regime in range(len(REGIME_NAMES))):
            continue
        start = int(t.randint(0, VALUE_COUNT, (1,), generator=generator).item())
        signature = (start, *candidate.tolist())
        if signature in signatures:
            continue
        signatures.add(signature)
        rows.append(t.cat([t.tensor([start]), candidate]))
    packed = t.stack(rows)
    return packed[:, 1:], packed[:, 0]


def build_disjoint_mixed_streams(
    config: TrainingConfig,
    *,
    seed: int,
    device: t.device,
    dev_examples: int = 90,
    final_test_examples: int = 180,
    long_test_examples: int = 90,
    long_n_data_tokens: int = 17,
) -> MixedSequenceStreams:
    """Build unique train/dev/final streams; every row contains all operations."""

    operations, starts = _enumerate_short_mixed_examples(config.train_data_tokens)
    required = config.steps * config.batch_size + dev_examples + final_test_examples
    if required > operations.shape[0]:
        raise ValueError(
            f"Requested {required} unique short streams, but only {operations.shape[0]} mixed streams exist."
        )
    generator = t.Generator().manual_seed(seed)
    selection = t.randperm(operations.shape[0], generator=generator)[:required]
    sequences = make_regime_sequences(
        operations[selection],
        starts[selection],
        config.train_data_tokens,
    )
    train_count = config.steps * config.batch_size
    train = sequences[:train_count].reshape(config.steps, config.batch_size, -1)
    dev = sequences[train_count : train_count + dev_examples]
    final = sequences[train_count + dev_examples :]
    long_operations, long_starts = _sample_unique_long_mixed_examples(
        n_examples=long_test_examples,
        n_data_tokens=long_n_data_tokens,
        generator=t.Generator().manual_seed(seed + 10_000),
    )
    long_test = make_regime_sequences(long_operations, long_starts, long_n_data_tokens)
    return MixedSequenceStreams(
        train.to(device),
        dev.to(device),
        final.to(device),
        long_test.to(device),
    )


class DenseTransformerBlock(nn.Module):
    """Equal-width dense control whose FFN executes only on graded token slots."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.d_expert),
            nn.GELU(),
            nn.Linear(config.d_expert, config.d_model),
        )

    def forward(self, hidden: t.Tensor, token_mask: t.Tensor | None = None) -> t.Tensor:
        attention_output, _ = self.attention(self.attention_norm(hidden))
        hidden = hidden + attention_output
        normalized = self.ffn_norm(hidden)
        if token_mask is None:
            update = self.ffn(normalized)
        else:
            if token_mask.shape != hidden.shape[:2]:
                raise ValueError("token_mask must match the batch and sequence axes.")
            flat_mask = token_mask.reshape(-1).bool()
            flat_update = normalized.new_zeros(normalized.numel() // normalized.shape[-1], normalized.shape[-1])
            if bool(flat_mask.any()):
                flat_update[flat_mask] = self.ffn(normalized.reshape(-1, normalized.shape[-1])[flat_mask])
            update = flat_update.reshape_as(hidden)
        return hidden + update


class DenseTransformer(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding.from_pretrained(
            sinusoidal_position_table(config.max_seq_len, config.d_model), freeze=True
        )
        self.blocks = nn.ModuleList([DenseTransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: t.Tensor, moe_token_mask: t.Tensor | None = None) -> t.Tensor:
        positions = t.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        for block in self.blocks:
            hidden = block(hidden, moe_token_mask)
        return self.lm_head(self.final_norm(hidden))


def train_dense_model(
    model: DenseTransformer,
    config: TrainingConfig,
    *,
    device: t.device,
    train_batches: t.Tensor | None = None,
    dev_sequences: t.Tensor | None = None,
) -> TrainingTrace:
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if train_batches is None or dev_sequences is None:
        streams = build_disjoint_mixed_streams(config, seed=config.seed, device=device)
        train_batches = streams.train_batches
        dev_sequences = streams.dev_sequences
    trace_steps, losses, accuracies = [], [], []
    for step in range(1, config.steps + 1):
        sequences = train_batches[step - 1]
        inputs = sequences[:, :-1]
        moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
        logits = model(inputs, moe_mask)
        loss = next_token_loss(logits, sequences)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % config.eval_every == 0 or step == config.steps:
            model.eval()
            with t.no_grad():
                eval_inputs = dev_sequences[:, :-1]
                eval_mask = eval_inputs.ge(REGIME_TOKEN_OFFSET) & eval_inputs.lt(DATA_TOKEN_OFFSET)
                eval_logits = model(eval_inputs, eval_mask)
            trace_steps.append(step)
            losses.append(float(loss.detach().item()))
            accuracies.append(next_token_accuracy(eval_logits, dev_sequences))
            model.train()
    model.eval()
    zeros = tuple(0.0 for _ in trace_steps)
    return TrainingTrace(tuple(trace_steps), tuple(losses), tuple(accuracies), zeros, zeros, zeros, zeros)


@t.inference_mode()
def routing_by_regime(model: SparseMoETransformer, sequences: t.Tensor) -> t.Tensor:
    """Hard-route fractions by operation for descriptive routing analysis."""

    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    route = model(inputs, capacity_factor=math.inf, moe_token_mask=mask).moe_outputs[-1].router
    hard_routes = route.topk_indices[..., 0][mask]
    labels = inputs[mask] - REGIME_TOKEN_OFFSET
    return t.stack(
        [
            F.one_hot(hard_routes[labels.eq(regime)], num_classes=model.config.n_experts)
            .float()
            .mean(dim=0)
            for regime in range(len(REGIME_NAMES))
        ]
    )


@t.inference_mode()
def evaluate_sparse(
    model: SparseMoETransformer,
    sequences: t.Tensor,
    *,
    capacity_factor: float | None = None,
    force_expert: int | None = None,
    ablate_experts: Iterable[int] = (),
) -> tuple[float, MoEForwardOutput]:
    inputs = sequences[:, :-1]
    moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    output = model(
        inputs,
        capacity_factor=capacity_factor,
        force_expert=force_expert,
        ablate_experts=ablate_experts,
        moe_token_mask=moe_mask,
    )
    return next_token_accuracy(output.logits, sequences), output.moe_outputs[-1]


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def clone_factorial_models(
    config: MoEConfig,
    *,
    seed: int,
) -> tuple[dict[str, SparseMoETransformer], DenseTransformer]:
    """Clone four sparse conditions and align the dense baseline's shared weights."""

    t.manual_seed(seed)
    base = SparseMoETransformer(config)
    sparse = {
        name: copy.deepcopy(base)
        for name in ("aux+z", "aux-only", "z-only", "neither")
    }
    dense = DenseTransformer(config)
    with t.no_grad():
        dense.token_embedding.weight.copy_(base.token_embedding.weight)
        dense.final_norm.load_state_dict(base.final_norm.state_dict())
        for sparse_block, dense_block in zip(base.blocks, dense.blocks, strict=True):
            dense_block.attention_norm.load_state_dict(sparse_block.attention_norm.state_dict())
            dense_block.attention.load_state_dict(sparse_block.attention.state_dict())
            dense_block.ffn_norm.load_state_dict(sparse_block.moe_norm.state_dict())
            dense_block.ffn.load_state_dict(sparse_block.moe.expert_mlps.experts[0].state_dict())
    return sparse, dense


def measured_compute_accounting(
    model: SparseMoETransformer,
    moe_output: MoEForwardOutput,
    token_mask: t.Tensor,
) -> dict[str, float]:
    """Count executed FFN slots and matmul FLOPs for this section's implementations.

    Sparse experts execute one padded ``experts x capacity`` buffer per
    sequence. The dense control gathers exactly the active operation positions.
    Bias adds and GELU are excluded; router matmul FLOPs are reported separately.
    """

    if moe_output.router.logits.shape[:-1] != token_mask.shape:
        raise ValueError("token_mask must match the routed batch and sequence axes.")
    active_tokens = int(token_mask.sum().item())
    routed_positions = token_mask.numel()
    batch = token_mask.shape[0]
    sparse_slots = (
        model.config.n_layers
        * batch
        * model.config.n_experts
        * moe_output.capacity.capacity
    )
    dense_slots = model.config.n_layers * active_tokens
    ffn_flops_per_slot = 4 * model.config.d_model * model.config.d_expert
    router_flops = (
        2
        * model.config.n_layers
        * routed_positions
        * model.config.d_model
        * model.config.n_experts
    )
    return {
        "active_operation_tokens": float(active_tokens),
        "router_evaluated_positions": float(model.config.n_layers * routed_positions),
        "sparse_executed_ffn_slots": float(sparse_slots),
        "dense_executed_ffn_slots": float(dense_slots),
        "sparse_ffn_matmul_flops": float(sparse_slots * ffn_flops_per_slot),
        "dense_ffn_matmul_flops": float(dense_slots * ffn_flops_per_slot),
        "sparse_router_matmul_flops": float(router_flops),
    }


def _context_probe_accuracy_with_control(
    model: SparseMoETransformer,
    dev_sequences: t.Tensor,
    final_test_sequences: t.Tensor,
    seed: int,
) -> tuple[float, float]:
    dev_features, dev_labels = delexicalized_router_event_features(model, dev_sequences)
    test_features, test_labels = delexicalized_router_event_features(model, final_test_sequences)
    weights = fit_router_probe(dev_features, dev_labels)
    probe_accuracy = float(predict_router_probe(test_features, weights).eq(test_labels).float().mean().item())
    shuffled_accuracies = []
    for offset in range(16):
        generator = t.Generator(device=dev_features.device).manual_seed(seed + 4_099 * offset)
        shuffled = dev_labels[
            t.randperm(dev_labels.numel(), generator=generator, device=dev_features.device)
        ]
        shuffled_weights = fit_router_probe(dev_features, shuffled)
        shuffled_accuracies.append(
            predict_router_probe(test_features, shuffled_weights).eq(test_labels).float().mean()
        )
    shuffled_accuracy = float(t.stack(shuffled_accuracies).mean().item())
    return probe_accuracy, shuffled_accuracy


def _run_training_experiment(
    *,
    device: str | t.device,
    steps: int = 180,
    seeds: Sequence[int] = (7, 19, 31),
    save_path: str | Path | None = None,
) -> SignatureResult:
    """Run paired aux/z factorials and exhaustive interventions across trained seeds."""

    device = t.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("The controlled experiment supports only CPU or CUDA devices.")
    if device.type == "cuda" and not t.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; no CPU fallback is permitted.")
    if not seeds:
        raise ValueError("seeds must contain at least one independent training seed.")
    config = MoEConfig()
    coefficients = {
        "aux+z": (TrainingConfig.aux_coefficient, TrainingConfig.z_coefficient),
        "aux-only": (TrainingConfig.aux_coefficient, 0.0),
        "z-only": (0.0, TrainingConfig.z_coefficient),
        "neither": (0.0, 0.0),
    }
    recorded: defaultdict[str, list[float]] = defaultdict(list)
    traces: dict[str, TrainingTrace] = {}
    representative_dev_routing = representative_routing = representative_preferred = None
    representative_requested = representative_kept = representative_intervention = None
    for seed_index, seed in enumerate(seeds):
        training = TrainingConfig(steps=steps, seed=int(seed))
        streams = build_disjoint_mixed_streams(training, seed=int(seed), device=device)
        sparse_models, dense = clone_factorial_models(config, seed=int(seed))
        for name, model in sparse_models.items():
            aux_coefficient, z_coefficient = coefficients[name]
            traces[f"seed-{seed}:{name}"] = train_sparse_model(
                model,
                training,
                aux_coefficient=aux_coefficient,
                z_coefficient=z_coefficient,
                device=device,
                train_batches=streams.train_batches,
                dev_sequences=streams.dev_sequences,
            )
        traces[f"seed-{seed}:dense"] = train_dense_model(
            dense,
            training,
            device=device,
            train_batches=streams.train_batches,
            dev_sequences=streams.dev_sequences,
        )

        final_inputs = streams.final_test_sequences[:, :-1]
        final_mask = final_inputs.ge(REGIME_TOKEN_OFFSET) & final_inputs.lt(DATA_TOKEN_OFFSET)
        condition_outputs: dict[str, MoEForwardOutput] = {}
        condition_measurements: defaultdict[str, dict[str, float]] = defaultdict(dict)
        for name, model in sparse_models.items():
            final_accuracy, moe_output = evaluate_sparse(
                model,
                streams.final_test_sequences,
                capacity_factor=config.capacity_factor,
            )
            long_accuracy, _ = evaluate_sparse(
                model,
                streams.long_test_sequences,
                capacity_factor=config.capacity_factor,
            )
            condition_outputs[name] = moe_output
            slug = name.replace("+", "_").replace("-", "_")
            recorded[f"{slug}_final_test_accuracy"].append(final_accuracy)
            recorded[f"{slug}_long_mixed_accuracy"].append(long_accuracy)
            recorded[f"{slug}_soft_probability_entropy"].append(
                normalized_router_entropy(moe_output.router.probabilities, final_mask)
            )
            recorded[f"{slug}_hard_load_entropy"].append(
                normalized_load_entropy(moe_output.capacity.requested_counts)
            )
            recorded[f"{slug}_dropped_fraction"].append(moe_output.capacity.dropped_fraction)
            recorded[f"{slug}_preferred_ablation_drop"].append(
                preferred_expert_ablation_drop(model, streams.dev_sequences, streams.final_test_sequences)
            )
            recorded[f"{slug}_router_logit_rms"].append(
                router_logit_rms(moe_output.router.logits, final_mask)
            )
            recorded[f"{slug}_router_log_partition_rms"].append(
                router_log_partition_rms(moe_output.router.logits, final_mask)
            )
            condition_measurements["hard_load_entropy"][name] = recorded[
                f"{slug}_hard_load_entropy"
            ][-1]
            condition_measurements["dropped_fraction"][name] = recorded[
                f"{slug}_dropped_fraction"
            ][-1]
            condition_measurements["router_logit_rms"][name] = recorded[
                f"{slug}_router_logit_rms"
            ][-1]
            condition_measurements["router_log_partition_rms"][name] = recorded[
                f"{slug}_router_log_partition_rms"
            ][-1]

        for outcome, values in condition_measurements.items():
            effects = paired_factorial_effects(values)
            for effect_name, value in effects.items():
                recorded[f"factorial_{effect_name}_{outcome}"].append(value)

        dense_logits = dense(final_inputs, final_mask)
        recorded["dense_equal_width_final_test_accuracy"].append(
            next_token_accuracy(dense_logits, streams.final_test_sequences)
        )
        long_inputs = streams.long_test_sequences[:, :-1]
        long_mask = long_inputs.ge(REGIME_TOKEN_OFFSET) & long_inputs.lt(DATA_TOKEN_OFFSET)
        recorded["dense_equal_width_long_mixed_accuracy"].append(
            next_token_accuracy(dense(long_inputs, long_mask), streams.long_test_sequences)
        )

        balanced = sparse_models["aux+z"]
        probe_accuracy, shuffled_probe_accuracy = _context_probe_accuracy_with_control(
            balanced,
            streams.dev_sequences,
            streams.final_test_sequences,
            int(seed),
        )
        dev_routing = routing_by_regime(balanced, streams.dev_sequences)
        final_routing = routing_by_regime(balanced, streams.final_test_sequences)
        preferred_experts = dev_routing.argmax(dim=-1)
        intervention = causal_expert_intervention_table(balanced, streams.final_test_sequences)
        regime_ids = t.arange(len(REGIME_NAMES), device=device)
        preferred_ablated = intervention.ablated_accuracy[regime_ids, preferred_experts]
        nonpreferred_mask = t.ones_like(intervention.ablated_accuracy, dtype=t.bool)
        nonpreferred_mask[regime_ids, preferred_experts] = False
        preferred_drop = (intervention.intact_accuracy - preferred_ablated).mean()
        nonpreferred_drop = (
            intervention.intact_accuracy[:, None].expand_as(intervention.ablated_accuracy)[nonpreferred_mask]
            - intervention.ablated_accuracy[nonpreferred_mask]
        ).mean()
        preferred_forced = intervention.forced_accuracy[regime_ids, preferred_experts]
        preferred_forced_drop = (intervention.intact_accuracy - preferred_forced).mean()
        nonpreferred_forced_drop = (
            intervention.intact_accuracy[:, None].expand_as(intervention.forced_accuracy)[nonpreferred_mask]
            - intervention.forced_accuracy[nonpreferred_mask]
        ).mean()
        recorded["context_only_router_probe_accuracy"].append(probe_accuracy)
        recorded["context_only_shuffled_label_probe_accuracy"].append(shuffled_probe_accuracy)
        recorded["preferred_expert_ablation_drop"].append(float(preferred_drop.item()))
        recorded["mean_nonpreferred_expert_ablation_drop"].append(float(nonpreferred_drop.item()))
        recorded["preferred_expert_forcing_drop"].append(float(preferred_forced_drop.item()))
        recorded["mean_nonpreferred_expert_forcing_drop"].append(float(nonpreferred_forced_drop.item()))

        permuted = copy.deepcopy(balanced)
        permuted.blocks[0].moe = permute_moe_experts(balanced.blocks[0].moe, (2, 0, 1))
        sample = final_inputs[:5]
        sample_mask = final_mask[:5]
        permutation_max_diff = float(
            (
                balanced(sample, capacity_factor=math.inf, moe_token_mask=sample_mask).logits
                - permuted(sample, capacity_factor=math.inf, moe_token_mask=sample_mask).logits
            ).abs().max().item()
        )
        recorded["coherent_expert_permutation_max_diff"].append(permutation_max_diff)

        accounting = measured_compute_accounting(
            balanced,
            condition_outputs["aux+z"],
            final_mask,
        )
        for key, value in accounting.items():
            recorded[key].append(value)
        recorded["sparse_total_parameters"].append(float(count_parameters(balanced)))
        recorded["dense_total_parameters"].append(float(count_parameters(dense)))

        if seed_index == 0:
            representative_dev_routing = dev_routing.detach().cpu()
            representative_routing = final_routing.detach().cpu()
            representative_preferred = preferred_experts.detach().cpu()
            representative_requested = condition_outputs[
                "aux+z"
            ].capacity.requested_counts.detach().cpu()
            representative_kept = condition_outputs["aux+z"].capacity.kept_counts.detach().cpu()
            representative_intervention = CausalInterventionResult(
                *(
                    value.detach().cpu()
                    for value in (
                        intervention.intact_accuracy,
                        intervention.ablated_accuracy,
                        intervention.forced_accuracy,
                    )
                )
            )

    if (
        representative_dev_routing is None
        or representative_routing is None
        or representative_preferred is None
        or representative_requested is None
        or representative_kept is None
        or representative_intervention is None
    ):
        raise ValueError("seeds must contain at least one seed.")
    seed_metrics = {key: tuple(values) for key, values in recorded.items()}
    metrics = {key: float(np.mean(values)) for key, values in seed_metrics.items()}
    result = SignatureResult(
        metrics=metrics,
        seed_metrics=seed_metrics,
        dev_routing_by_regime=representative_dev_routing,
        routing_by_regime=representative_routing,
        preferred_experts=representative_preferred,
        requested_counts=representative_requested,
        kept_counts=representative_kept,
        intervention=representative_intervention,
        traces=traces,
    )
    if save_path is not None:
        render_signature_result(result, save_path)
    return result


def run_cpu_experiment(
    *,
    steps: int = 180,
    seeds: Sequence[int] = (7, 19, 31),
    save_path: str | Path | None = None,
) -> SignatureResult:
    """Complete learner contract: deterministic local training with no GPU requirement."""

    return _run_training_experiment(
        device="cpu",
        steps=steps,
        seeds=seeds,
        save_path=save_path,
    )


def render_signature_result(result: SignatureResult, save_path: str | Path | None = None):
    """Render performance, routing, factorial controls, accounting, and interventions."""

    colors = {"aux+z": "#18796b", "aux-only": "#3e8e7e", "z-only": "#d69b38", "neither": "#c45a3c", "dense": "#3568a8"}
    fig, axes = plt.subplots(2, 3, figsize=(16.4, 9.2), constrained_layout=True)
    ax = axes[0, 0]
    conditions = ("aux+z", "aux-only", "z-only", "neither", "dense")
    metric_keys = (
        "aux_z_final_test_accuracy",
        "aux_only_final_test_accuracy",
        "z_only_final_test_accuracy",
        "neither_final_test_accuracy",
        "dense_equal_width_final_test_accuracy",
    )
    long_metric_keys = (
        "aux_z_long_mixed_accuracy",
        "aux_only_long_mixed_accuracy",
        "z_only_long_mixed_accuracy",
        "neither_long_mixed_accuracy",
        "dense_equal_width_long_mixed_accuracy",
    )
    x = np.arange(len(conditions))
    width = 0.36
    ax.bar(
        x - width / 2,
        [result.metrics[key] for key in metric_keys],
        width,
        color=[colors[name] for name in conditions],
        label="final mixed",
    )
    ax.bar(
        x + width / 2,
        [result.metrics[key] for key in long_metric_keys],
        width,
        color=[colors[name] for name in conditions],
        alpha=0.45,
        hatch="//",
        label="long mixed",
    )
    for index, (final_key, long_key) in enumerate(zip(metric_keys, long_metric_keys, strict=True)):
        ax.scatter(
            np.full(len(result.seed_metrics[final_key]), index - width / 2),
            result.seed_metrics[final_key],
            color="#111111",
            s=14,
            zorder=3,
        )
        ax.scatter(
            np.full(len(result.seed_metrics[long_key]), index + width / 2),
            result.seed_metrics[long_key],
            color="#111111",
            marker="x",
            s=20,
            zorder=3,
        )
    ax.axhline(
        TASK_CHANCE_ACCURACY,
        color="#222222",
        ls="--",
        lw=1.2,
        label=f"uniform chance over {len(TASK_EVALUATOR_SUPPORT)} logits",
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("next-token accuracy")
    ax.set_xticks(x, conditions)
    ax.set_title("A. Disjoint final and longer mixed tests")
    ax.tick_params(axis="x", rotation=18)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[0, 1]
    heatmap = ax.imshow(result.routing_by_regime.numpy(), vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(result.routing_by_regime.shape[1]), [f"expert {i}" for i in range(result.routing_by_regime.shape[1])])
    ax.set_yticks(range(3), REGIME_NAMES)
    ax.set_title("B. Final routes; preferred expert selected on dev")
    for row in range(3):
        for column in range(result.routing_by_regime.shape[1]):
            value = float(result.routing_by_regime[row, column])
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.55 else "#111111")
    fig.colorbar(heatmap, ax=ax, fraction=0.046, label="fraction of routed tokens")
    ax.text(
        0.0,
        -0.19,
        (
            f"delexicalized context probe: {result.metrics['context_only_router_probe_accuracy']:.3f}; "
            f"chance: {ROUTER_PROBE_CHANCE_ACCURACY:.3f}"
        ),
        transform=ax.transAxes,
        fontsize=9,
    )

    ax = axes[0, 2]
    effect_keys = (
        "factorial_aux_main_effect_hard_load_entropy",
        "factorial_aux_main_effect_dropped_fraction",
        "factorial_z_main_effect_router_log_partition_rms",
    )
    effect_labels = ("aux -> hard entropy", "aux -> drop fraction", "z -> logZ RMS")
    effect_colors = (colors["aux+z"], colors["aux-only"], colors["z-only"])
    ax.bar(effect_labels, [result.metrics[key] for key in effect_keys], color=effect_colors)
    for index, key in enumerate(effect_keys):
        ax.scatter(np.full(len(result.seed_metrics[key]), index), result.seed_metrics[key], color="#111111", s=18)
    ax.axhline(0, color="#222222", lw=1)
    ax.set_ylabel("paired main effect: with - without")
    ax.set_title("C. Paired 2x2 regularizer effects")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 0]
    intervention = result.intervention
    ablation_drop = intervention.intact_accuracy[:, None] - intervention.ablated_accuracy
    heatmap = ax.imshow(ablation_drop.numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(ablation_drop.shape[1]), [f"expert {i}" for i in range(ablation_drop.shape[1])])
    ax.set_yticks(range(3), REGIME_NAMES)
    for regime in range(3):
        for expert in range(ablation_drop.shape[1]):
            marker = "*" if expert == int(result.preferred_experts[regime]) else ""
            ax.text(expert, regime, f"{float(ablation_drop[regime, expert]):+.2f}{marker}", ha="center", va="center", fontsize=9)
    ax.set_title("D. Exhaustive fixed-model ablations; * = dev preferred")
    fig.colorbar(heatmap, ax=ax, fraction=0.046, label="intact - ablated accuracy")

    ax = axes[1, 1]
    dense_flops = result.metrics["dense_ffn_matmul_flops"]
    accounting_values = [
        result.metrics["sparse_ffn_matmul_flops"] / dense_flops,
        1.0,
        (result.metrics["sparse_ffn_matmul_flops"] + result.metrics["sparse_router_matmul_flops"]) / dense_flops,
    ]
    ax.bar(["sparse FFN", "dense FFN", "sparse + router"], accounting_values, color=[colors["aux+z"], colors["dense"], "#d69b38"])
    ax.set_ylabel("matmul FLOPs / dense FFN FLOPs")
    ax.set_title("E. Measured slots and router overhead")
    ax.text(
        0.02,
        0.95,
        (
            f"FFN slots: {result.metrics['sparse_executed_ffn_slots']:.0f} sparse / "
            f"{result.metrics['dense_executed_ffn_slots']:.0f} dense\n"
            f"router positions: {result.metrics['router_evaluated_positions']:.0f}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 2]
    scale_keys = (
        "aux_z_router_log_partition_rms",
        "aux_only_router_log_partition_rms",
        "z_only_router_log_partition_rms",
        "neither_router_log_partition_rms",
    )
    ax.bar(
        conditions[:4],
        [result.metrics[key] for key in scale_keys],
        color=[colors[name] for name in conditions[:4]],
    )
    for index, key in enumerate(scale_keys):
        ax.scatter(np.full(len(result.seed_metrics[key]), index), result.seed_metrics[key], color="#111111", s=18)
    ax.set_ylabel("RMS logsumexp(router logits)")
    ax.set_title("F. z-loss controls absolute router scale")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Sparse MoE: paired regularizers, context controls, and scoped interventions", fontsize=15)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------------------------
# Planted-specialist control: plumbing around the hand-set router you write in the notebook.
# ---------------------------------------------------------------------------------------------

PLANTED_OPERATION_DIMS = (16, 18, 20)  # the embedding dimension that carries each operation token
PLANTED_VALUE_DIMS = (0, 1, 2, 3, 4)  # data tokens are one-hot here, so the unembedding reads only these
PLANTED_SCRATCH_DIMS = (8, 9, 10, 11, 12)  # the only place attention may write, out of the unembedding's reach


def restrict_planted_shortcuts(model: nn.Module) -> None:
    """Make the experts the only way to turn a value into an answer.

    Without this the toy task is solved by attention alone, and ablating an expert would show nothing even
    in a model whose experts are specialised. Data tokens get one-hot embeddings, attention may only write
    into scratch dimensions the unembedding cannot read, and the router and embeddings are frozen. What is
    left to train is the experts (which read the scratch dimensions and write the answer) and attention
    (which has to carry the previous value to them).
    """

    block = model.blocks[0]
    with t.no_grad():
        embedding = model.token_embedding.weight
        for row in range(embedding.shape[0]):
            if not REGIME_TOKEN_OFFSET <= row < DATA_TOKEN_OFFSET:
                embedding[row] = 0
        for value, dim in enumerate(PLANTED_VALUE_DIMS):
            embedding[DATA_TOKEN_OFFSET + value, dim] = 3.0
        out_mask = t.zeros_like(block.attention.out.weight)
        out_mask[list(PLANTED_SCRATCH_DIMS), :] = 1
        block.attention.out.weight.mul_(out_mask)
        block.attention.out.bias.zero_()
    block.attention.out.weight.register_hook(lambda grad: grad * out_mask)
    for parameter in (
        block.moe.router.weight,
        block.moe.router.bias,
        model.token_embedding.weight,
        block.attention.out.bias,
    ):
        parameter.requires_grad_(False)


def preferred_expert_ablation_drop(
    model: nn.Module, dev_sequences: t.Tensor, final_sequences: t.Tensor
) -> float:
    """Mean accuracy lost when each operation's dev-preferred expert is ablated, measured on final data."""

    preferred = routing_by_regime(model, dev_sequences).argmax(dim=-1)
    table = causal_expert_intervention_table(model, final_sequences)
    operations = t.arange(len(REGIME_NAMES))
    return float((table.intact_accuracy - table.ablated_accuracy[operations, preferred]).mean())


def measure_model(model: nn.Module, streams: MixedSequenceStreams) -> dict[str, float]:
    """Accuracy, hard-load entropy and preferred-expert ablation drop of one trained sparse model."""

    accuracy, moe_output = evaluate_sparse(
        model, streams.final_test_sequences, capacity_factor=model.config.capacity_factor
    )
    return {
        "accuracy": accuracy,
        "load_entropy": normalized_load_entropy(moe_output.capacity.requested_counts),
        "ablation_drop": preferred_expert_ablation_drop(
            model, streams.dev_sequences, streams.final_test_sequences
        ),
    }


def render_accuracy_hides_routing(
    result: SignatureResult,
    planted: Sequence[dict[str, float]],
    save_path: str | Path | None = None,
):
    """Accuracy, load entropy and expert-ablation drop for the four aux/z conditions and the planted control."""

    conditions = ("aux+z", "aux-only", "z-only", "neither")
    slugs = [name.replace("+", "_").replace("-", "_") for name in conditions]
    labels = [*conditions, "planted\nspecialists"]
    colors = ["#4C78A8"] * 4 + ["#E45756"]
    series = {
        "accuracy": [list(result.seed_metrics[f"{slug}_final_test_accuracy"]) for slug in slugs]
        + [[row["accuracy"] for row in planted]],
        "load entropy": [list(result.seed_metrics[f"{slug}_hard_load_entropy"]) for slug in slugs]
        + [[row["load_entropy"] for row in planted]],
        "accuracy lost when the preferred\nexpert is ablated": [
            list(result.seed_metrics[f"{slug}_preferred_ablation_drop"]) for slug in slugs
        ]
        + [[row["ablation_drop"] for row in planted]],
    }
    fig = plt.figure(figsize=(11, 7))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    titles = ["A. Task accuracy (final data)", "B. Hard load entropy (1 = balanced, 0 = collapsed)", "C. Expert-ablation drop"]
    for axis, (name, values), title in zip(axes, series.items(), titles, strict=True):
        for position, (seed_values, color) in enumerate(zip(values, colors, strict=True)):
            axis.scatter(
                [position] * len(seed_values), seed_values, color=color, s=55, alpha=0.85, zorder=3,
                label="one seed" if position == 0 else None,
            )
            axis.hlines(np.mean(seed_values), position - 0.3, position + 0.3, color=color, linewidth=2.5, zorder=2)
        axis.set_xticks(range(len(labels)), labels)
        axis.set_ylim(-0.05, 1.05)
        axis.set_ylabel(name)
        axis.set_title(title, fontsize=11)
        axis.grid(axis="y", alpha=0.3)
    axes[0].axhline(1 / VOCAB_SIZE, color="gray", linestyle="--", label="chance (1/15)")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[2].axhline(0, color="gray", linestyle="--", label="no effect")
    axes[2].legend(loc="center left", fontsize=8)
    fig.suptitle("Accuracy hides routing: the trained models look alike; only planted specialists show an ablation drop", fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


# The functions above call things you wrote in the notebook (they live in `solutions.py` too). Importing
# that module at load time would be circular, so the names are looked up the first time a function runs.
_NOTEBOOK_NAMES = (
    "make_regime_sequences",
    "next_token_loss",
    "SparseMoETransformer",
    "delexicalized_router_event_features",
    "fit_router_probe",
    "predict_router_probe",
    "train_sparse_model",
    "paired_factorial_effects",
    "causal_expert_intervention_table",
    "permute_moe_experts",
)


def _call_with_notebook_names(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        from part2_mixture_of_experts import solutions

        for name in _NOTEBOOK_NAMES:
            globals()[name] = getattr(solutions, name)
        return function(*args, **kwargs)

    return wrapper


for _name in (
    "build_disjoint_mixed_streams",
    "train_dense_model",
    "clone_factorial_models",
    "_context_probe_accuracy_with_control",
    "_run_training_experiment",
    "preferred_expert_ablation_drop",
    "measure_model",
):
    globals()[_name] = _call_with_notebook_names(globals()[_name])


# ---------------------------------------------------------------------------
# Part 5: a real MoE (Granite-3.1 1B-A400M). Plumbing only; the exercises live in the lesson.
# ---------------------------------------------------------------------------

GRANITE_MOE = "ibm-granite/granite-3.1-1b-a400m-base"
GRANITE_MOE_REVISION = "408b6e90baab8cf24f4aa9f8e19703ffa0a53b29"
DOMAINS = ("code", "prose", "arithmetic")


def load_granite_moe(device: t.device):
    """Load Granite-MoE at a pinned revision: bfloat16 on CUDA, float32 on CPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GRANITE_MOE, revision=GRANITE_MOE_REVISION)
    dtype = t.bfloat16 if device.type == "cuda" else t.float32
    model = AutoModelForCausalLM.from_pretrained(GRANITE_MOE, revision=GRANITE_MOE_REVISION, dtype=dtype)
    return model.to(device).eval(), tokenizer


def make_domain_texts(n: int = 48, seed: int = 0) -> dict[str, list[str]]:
    """Templated snippets of three kinds: Python functions, short prose, and columns of sums."""
    import random

    rng = random.Random(seed)
    names = ["alice", "bob", "carol", "dave", "erin", "frank"]
    verbs = ["total", "count", "scale", "merge", "clean", "score"]
    code = []
    for _ in range(n):
        f, v, a, b = rng.choice(verbs), rng.choice(names), rng.randint(2, 9), rng.randint(10, 99)
        code.append(
            f"def {f}_{v}(items):\n    result = []\n    for x in items:\n        if x > {b}:\n"
            f"            result.append(x * {a})\n    return result\n"
        )
    places = ["the market", "the river", "the library", "the old station", "the garden", "the harbour"]
    times = ["early in the morning", "after dinner", "on a rainy afternoon", "late at night", "before the storm"]
    feelings = ["tired but happy", "a little nervous", "surprisingly calm", "quietly proud", "lost in thought"]
    prose = []
    for _ in range(n):
        who, where, when, feel = rng.choice(names).title(), rng.choice(places), rng.choice(times), rng.choice(feelings)
        prose.append(
            f"{who} walked to {where} {when}. The streets were quiet, and {who} felt {feel} as the lights came on one by one."
        )
    arithmetic = []
    for _ in range(n):
        rows = []
        for _ in range(4):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            op = rng.choice(["+", "-"])
            rows.append(f"{a} {op} {b} = {a + b if op == '+' else a - b}")
        arithmetic.append("\n".join(rows) + "\n")
    return {"code": code, "prose": prose, "arithmetic": arithmetic}


def moe_block(model, layer: int):
    """The sparse MoE block of one Granite decoder layer."""
    return model.model.layers[layer].block_sparse_moe


def encode_domains(tokenizer, texts: dict[str, list[str]], device: t.device) -> dict[str, dict[str, t.Tensor]]:
    return {d: tokenizer(items, return_tensors="pt", padding=True).to(device) for d, items in texts.items()}


@t.inference_mode()
def loss_by_domain(model, tokenizer, texts: dict[str, list[str]], *, batch_size: int = 16) -> dict[str, float]:
    """Mean next-token cross-entropy (nats) over the real tokens of each domain."""
    device = next(model.parameters()).device
    out = {}
    for domain, items in texts.items():
        total, count = 0.0, 0
        for i in range(0, len(items), batch_size):
            enc = tokenizer(items[i : i + batch_size], return_tensors="pt", padding=True).to(device)
            logits = model(**enc).logits.float()
            target = enc.input_ids[:, 1:]
            mask = enc.attention_mask[:, 1:].bool()
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), target.flatten(), reduction="none").view_as(target)
            total += float(loss[mask].sum())
            count += int(mask.sum())
        out[domain] = total / count
    return out


def expert_load_entropy(choices: t.Tensor, num_experts: int) -> float:
    """Entropy of the expert-usage histogram, divided by log(num_experts): 1 is perfectly even."""
    counts = t.bincount(choices.flatten(), minlength=num_experts).float()
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log()).sum() / math.log(num_experts))
