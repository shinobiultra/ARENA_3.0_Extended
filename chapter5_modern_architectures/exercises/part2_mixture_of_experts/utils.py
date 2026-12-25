"""Plumbing for [5.2] Mixture of Experts from Scratch: shared containers, data streams, the dense baseline,
evaluation helpers, compute accounting and plotting.

Nothing in here is a method you are learning. The routing, capacity, dispatch, expert and loss code, the
training loop, the experiments and every intervention live in the notebook. Where a helper needs something
you built (the sequence builder, the model class, the loss), you pass it in as an argument.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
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


def prefix_only_operation_accuracy(n_data_tokens: int) -> float:
    """Best accuracy any guesser of the current operation can reach from the earlier operations alone.

    Every row contains all three operations, so the operations are not independent: late in a row the
    operation that hasn't appeared yet is more likely. This enumerates every operation string of the
    stream (``n_data_tokens - 1`` operations, all three present) and averages, over positions, the
    accuracy of guessing the most common next operation for each prefix. Start values carry no
    information about the operations, so they don't enter.
    """

    strings = [s for s in itertools.product(range(len(REGIME_NAMES)), repeat=n_data_tokens - 1) if len(set(s)) == len(REGIME_NAMES)]
    accuracies = []
    for position in range(n_data_tokens - 1):
        counts: defaultdict[tuple[int, ...], list[int]] = defaultdict(lambda: [0] * len(REGIME_NAMES))
        for string in strings:
            counts[string[:position]][string[position]] += 1
        accuracies.append(sum(max(c) for c in counts.values()) / len(strings))
    return sum(accuracies) / len(accuracies)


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
    training_dropped_fraction: float = 0.0  # over every training batch, not only the traced steps


@dataclass(frozen=True)
class MixedSequenceStreams:
    train_batches: t.Tensor
    dev_sequences: t.Tensor
    final_test_sequences: t.Tensor


@dataclass(frozen=True)
class AblationLossMap:
    intact_loss: t.Tensor  # (operations,) mean cross-entropy after each operation's tokens
    loss_change: t.Tensor  # (operations, experts) loss with that expert removed, minus intact_loss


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


def build_disjoint_mixed_streams(
    config: TrainingConfig,
    *,
    seed: int,
    device: t.device,
    make_sequences,
    dev_examples: int = 90,
    final_test_examples: int = 180,
) -> MixedSequenceStreams:
    """Build unique train/dev/final streams with your `make_regime_sequences`; every row contains all operations."""

    operations, starts = _enumerate_short_mixed_examples(config.train_data_tokens)
    required = config.steps * config.batch_size + dev_examples + final_test_examples
    if required > operations.shape[0]:
        raise ValueError(
            f"Requested {required} unique short streams, but only {operations.shape[0]} mixed streams exist."
        )
    generator = t.Generator().manual_seed(seed)
    selection = t.randperm(operations.shape[0], generator=generator)[:required]
    sequences = make_sequences(
        operations[selection],
        starts[selection],
        config.train_data_tokens,
    )
    train_count = config.steps * config.batch_size
    train = sequences[:train_count].reshape(config.steps, config.batch_size, -1)
    dev = sequences[train_count : train_count + dev_examples]
    final = sequences[train_count + dev_examples :]
    return MixedSequenceStreams(train.to(device), dev.to(device), final.to(device))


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
    loss_fn,
    train_batches: t.Tensor,
    dev_sequences: t.Tensor,
) -> TrainingTrace:
    """Train the equal-width dense control with your `next_token_loss`, on the same batches as the sparse models."""

    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    trace_steps, losses, accuracies = [], [], []
    for step in range(1, config.steps + 1):
        sequences = train_batches[step - 1]
        inputs = sequences[:, :-1]
        moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
        logits = model(inputs, moe_mask)
        loss = loss_fn(logits, sequences)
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
def routing_by_regime(model: nn.Module, sequences: t.Tensor) -> t.Tensor:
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
    model: nn.Module,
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
    model_class: type[nn.Module],
) -> tuple[dict[str, nn.Module], DenseTransformer]:
    """Build one `model_class` (your SparseMoETransformer), copy it into the four aux/z conditions, and align
    the dense baseline's shared weights with it."""

    t.manual_seed(seed)
    base = model_class(config)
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
    model: nn.Module,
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


# ---------------------------------------------------------------------------------------------
# Part 4: plumbing around the experiments you run in the notebook, and their figures.
# ---------------------------------------------------------------------------------------------

PLANTED_OPERATION_DIMS = (16, 18, 20)  # the embedding dimension that carries each operation token
FACTORIAL_CONDITIONS = ("aux+z", "aux-only", "z-only", "neither")
ROAD_CONDITIONS = (("learned", "open"), ("planted", "open"), ("learned", "closed"), ("planted", "closed"))


def use_block_class(model: nn.Module, block_class: type[nn.Module]) -> nn.Module:
    """Rewire every block of `model` to run `block_class.forward`, keeping its weights.

    `block_class` must be a subclass of the model's block class with no parameters of its own (your
    `ClosedRoadBlock`), so the model's initialization, and therefore the comparison, is unchanged.
    """

    for block in model.blocks:
        if not isinstance(block, block_class.__mro__[1]):
            raise TypeError(f"{block_class.__name__} must subclass the model's block class.")
        block.__class__ = block_class
    return model


def _seed_dots(axis, values_by_column, colors, labels):
    for position, (values, color) in enumerate(zip(values_by_column, colors, strict=True)):
        axis.scatter([position] * len(values), values, color=color, s=55, alpha=0.85, zorder=3,
                     label="one seed" if position == 0 else None)
        axis.hlines(np.mean(values), position - 0.3, position + 0.3, color=color, linewidth=2.5, zorder=2)
    axis.set_xticks(range(len(labels)), labels)
    axis.grid(axis="y", alpha=0.3)


def plot_accuracy_hides_routing(rows: Sequence[dict], save_path: str | Path | None = None):
    """Accuracy, hard load entropy and own-expert ablation loss for the four aux/z conditions (and dense accuracy)."""

    by = {name: [row for row in rows if row["condition"] == name] for name in (*FACTORIAL_CONDITIONS, "dense")}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _seed_dots(axes[0], [[r["accuracy"] for r in by[name]] for name in (*FACTORIAL_CONDITIONS, "dense")],
               ["#4C78A8"] * 4 + ["#9aa5b1"], [*FACTORIAL_CONDITIONS, "dense\nFFN"])
    axes[0].axhline(TASK_CHANCE_ACCURACY, color="gray", linestyle="--", label="chance (1/15)")
    axes[0].set(ylim=(-0.05, 1.05), ylabel="accuracy on final data", title="A. Task accuracy")
    axes[0].legend(loc="lower left", fontsize=8)
    _seed_dots(axes[1], [[r["load_entropy"] for r in by[name]] for name in FACTORIAL_CONDITIONS], ["#4C78A8"] * 4,
               list(FACTORIAL_CONDITIONS))
    axes[1].set(ylim=(-0.05, 1.05), ylabel="hard load entropy", title="B. Load entropy (1 = balanced, 0 = collapsed)")
    _seed_dots(axes[2], [[r["own_expert_loss_change"] for r in by[name]] for name in FACTORIAL_CONDITIONS],
               ["#4C78A8"] * 4, list(FACTORIAL_CONDITIONS))
    axes[2].axhline(0, color="gray", linestyle="--", label="no effect")
    axes[2].set(ylabel="loss change (nats)", title="C. Loss change when each token loses its own expert")
    axes[2].set_ylim(top=1.35 * axes[2].get_ylim()[1])  # room for the legend above the dots
    axes[2].legend(loc="upper left", fontsize=8)
    fig.suptitle("Same task, same capacity: four ways of training the router", fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def _heatmap(axis, matrix, vmax, cmap, title, row_labels=True):
    matrix = np.asarray(matrix, dtype=float)
    image = axis.imshow(matrix, vmin=0, vmax=vmax, cmap=cmap)
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, f"{value + 0.0:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=8,
                  color="white" if value > 0.6 * vmax else "black")
    axis.set_xticks(range(matrix.shape[1]), [f"E{e}" for e in range(matrix.shape[1])])
    axis.set_yticks(range(matrix.shape[0]), REGIME_NAMES if row_labels else [])
    axis.set_title(title, fontsize=9)
    return image


def plot_routing_vs_ablation(results: dict[tuple[str, str], list[dict]], save_path: str | Path | None = None):
    """For each (routing, road) model: routing fractions beside ablation loss changes, plus per-seed summaries.

    `results[(routing, road)]` is a list over seeds of dicts with `routing` (operations x experts, fractions),
    `loss_change` (operations x experts, nats), `own_expert_loss_change` and `no_expert_accuracy`.
    The heatmaps show the first seed; every ablation heatmap shares one colour scale.
    """

    vmax = max(float(np.max(np.asarray(seed_result["loss_change"]))) for runs in results.values() for seed_result in runs)
    fig = plt.figure(figsize=(17, 7.2))
    grid = fig.add_gridspec(2, 6, width_ratios=[1, 1, 0.15, 1, 1, 1.5], wspace=0.35, hspace=0.45)
    road_rows = {"open": 0, "closed": 1}
    for routing, column in (("learned", 0), ("planted", 3)):
        for road, row in road_rows.items():
            first = results[(routing, road)][0]
            _heatmap(fig.add_subplot(grid[row, column]), first["routing"], 1.0, "Blues",
                     f"{routing} router, road {road}\nrouting fraction")
            image = _heatmap(fig.add_subplot(grid[row, column + 1]), first["loss_change"], vmax, "Reds",
                             f"{routing} router, road {road}\nloss change when removed (nats)", row_labels=False)
    colorbar_axis = fig.add_axes([0.105, 0.035, 0.5, 0.015])
    fig.colorbar(image, cax=colorbar_axis, orientation="horizontal", label="loss change (nats), same scale in all four ablation maps")
    labels = [f"{routing}\n{road}" for routing, road in ROAD_CONDITIONS]
    colors = ["#9aa5b1", "#9aa5b1", "#d1495b", "#d1495b"]
    damage_axis = fig.add_subplot(grid[0, 5])
    _seed_dots(damage_axis, [[r["own_expert_loss_change"] for r in results[c]] for c in ROAD_CONDITIONS], colors, labels)
    damage_axis.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    damage_axis.set(ylabel="nats", title="Loss change when each token\nloses its own expert (all seeds)")
    damage_axis.legend(loc="upper left", fontsize=8)
    control_axis = fig.add_subplot(grid[1, 5])
    _seed_dots(control_axis, [[r["no_expert_accuracy"] for r in results[c]] for c in ROAD_CONDITIONS], colors, labels)
    control_axis.axhline(1 / VALUE_COUNT, color="gray", linestyle="--", label="guessing among 5 values")
    control_axis.set(ylim=(-0.05, 1.05), ylabel="accuracy", title="Control: accuracy with every\nexpert removed")
    control_axis.legend(loc="center left", fontsize=8)
    fig.suptitle("Routing (blue) beside what removing each expert costs (red); heatmaps are the first seed", fontsize=12)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def plot_learned_shortcut(rows: Sequence[dict], save_path: str | Path | None = None):
    """What open-road models rely on, against their training capacity; every line is one seed.

    Left: the loss change when each token loses its own expert. Middle and right: accuracy after removing either
    road, for the planted and the learned router. Each row has `routing`, `seed`, `train_capacity`,
    `dropped_in_training` (over all training batches), and, measured at unlimited capacity,
    `own_expert_loss_change`, `no_expert_accuracy` and `no_attention_write_accuracy`.
    """

    capacities = sorted({row["train_capacity"] for row in rows})
    seeds = sorted({row["seed"] for row in rows})

    def lines(axis, routing, key, color, marker, label):
        for index, seed in enumerate(seeds):
            values = {row["train_capacity"]: row[key] for row in rows if row["seed"] == seed and row["routing"] == routing}
            axis.plot(range(len(capacities)), [values[c] for c in capacities], marker=marker, color=color, alpha=0.75,
                      label=label if index == 0 else None)

    def label_capacities(axis, routings):
        labels = []
        for capacity in capacities:
            label = "unlimited" if math.isinf(capacity) else str(capacity)
            for routing in routings:
                dropped = [r["dropped_in_training"] for r in rows if r["train_capacity"] == capacity and r["routing"] == routing]
                label += f"\n{routing + ' ' if len(routings) > 1 else ''}{np.mean(dropped):.0%}"
            labels.append(label)
        axis.set_xticks(range(len(capacities)), labels)
        axis.set_xlabel("capacity_factor in training, and share of tokens dropped in training")
        axis.grid(axis="y", alpha=0.3)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    lines(axes[0], "planted", "own_expert_loss_change", "#5b4b8a", "o", "planted router (one line per seed)")
    lines(axes[0], "learned", "own_expert_loss_change", "#8a8f98", "o", "learned router (one line per seed)")
    label_capacities(axes[0], ("planted", "learned"))
    axes[0].set(ylabel="nats", title="Loss change when each token loses its own expert")
    axes[0].legend(loc="upper left", fontsize=9)
    for axis, routing in zip(axes[1:], ("planted", "learned")):
        lines(axis, routing, "no_expert_accuracy", "#d1495b", "o", "every expert removed")
        lines(axis, routing, "no_attention_write_accuracy", "#2a7f62", "s", "attention's direct write removed")
        axis.axhline(1 / VALUE_COUNT, color="gray", linestyle="--", label="guessing among 5 values")
        label_capacities(axis, (routing,))
        axis.set(ylim=(-0.03, 1.4), yticks=np.arange(0, 1.01, 0.2), ylabel="accuracy",
                 title=f"{routing.capitalize()} router: accuracy with one road removed")
        axis.legend(loc="upper left", fontsize=9)
    fig.suptitle("Two roads to the answer, both open in training; everything is measured at unlimited capacity", fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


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


def make_disjoint_domain_texts(names: Sequence[str], n: int = 48, seed: int = 0) -> dict[str, dict[str, list[str]]]:
    """One set of texts per name (as from `make_domain_texts`), with no text used twice, within or across sets."""
    needed = n * len(names)
    pool = {d: list(dict.fromkeys(texts)) for d, texts in make_domain_texts(needed * 8, seed).items()}
    if min(map(len, pool.values())) < needed:
        raise ValueError("The templates don't have that many distinct texts.")
    return {name: {d: texts[i * n : (i + 1) * n] for d, texts in pool.items()} for i, name in enumerate(names)}


def assert_disjoint_texts(text_sets: dict[str, dict[str, list[str]]]) -> None:
    """Stop if any text appears in two of the sets, so experts are never chosen on texts they're scored on."""
    for (a, texts_a), (b, texts_b) in itertools.combinations(text_sets.items(), 2):
        for domain in DOMAINS:
            shared = set(texts_a[domain]) & set(texts_b[domain])
            assert not shared, f"{len(shared)} {domain} texts are in both {a!r} and {b!r}"


def moe_block(model, layer: int):
    """The sparse MoE block of one Granite decoder layer."""
    return model.model.layers[layer].block_sparse_moe


def encode_domains(tokenizer, texts: dict[str, list[str]], device: t.device) -> dict[str, dict[str, t.Tensor]]:
    return {d: tokenizer(items, return_tensors="pt", padding=True).to(device) for d, items in texts.items()}


@t.inference_mode()
def loss_by_domain(model, tokenizer, texts: dict[str, list[str]], *, batch_size: int = 16) -> dict[str, float]:
    """Mean next-token cross-entropy (nats) of each domain, over pairs of adjacent real (non-padding) tokens."""
    device = next(model.parameters()).device
    out = {}
    for domain, items in texts.items():
        total, count = 0.0, 0
        for i in range(0, len(items), batch_size):
            enc = tokenizer(items[i : i + batch_size], return_tensors="pt", padding=True).to(device)
            logits = model(**enc).logits.float()
            target = enc.input_ids[:, 1:]
            real = enc.attention_mask.bool()
            mask = real[:, 1:] & real[:, :-1]  # the tokenizer pads on the left: skip padding -> first real token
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


# ---------------------------------------------------------------------------
# Held-out quiz: one figure for every quiz run.
# ---------------------------------------------------------------------------


def plot_quiz_runs(panels: Sequence[dict], save_path: str | Path | None = None):
    """One panel per quiz question: every run as a dot, the mean as a bar, and the answer intervals shaded.

    Each panel is a dict with `title`, `ylabel`, `values` (label -> list of run values) and, for an interval
    question, `edges` (the four edges between intervals a to e), `key` (the answer's letter) and `ylim`
    (the outer ends of intervals a and e on the plot). `log=True` draws a log y axis.
    """

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.0))
    for axis, panel in zip(np.atleast_1d(axes), panels, strict=True):
        labels = list(panel["values"])
        _seed_dots(axis, [panel["values"][label] for label in labels], ["#4C78A8"] * len(labels), labels)
        if panel.get("log"):
            axis.set_yscale("log")
        if panel.get("edges") is not None:
            bounds = [panel["ylim"][0], *panel["edges"], panel["ylim"][1]]
            for index, letter in enumerate("abcde"):
                is_key = letter == panel["key"]
                axis.axhspan(bounds[index], bounds[index + 1], color="#2a9d8f" if is_key else "#adb5bd",
                             alpha=0.3 if is_key else 0.12 * (index % 2), zorder=0)
                middle = np.sqrt(bounds[index] * bounds[index + 1]) if panel.get("log") else (bounds[index] + bounds[index + 1]) / 2
                axis.text(1.02, middle, letter, transform=axis.get_yaxis_transform(), va="center", fontsize=10,
                          fontweight="bold" if is_key else "normal")
            for edge in panel["edges"]:
                axis.axhline(edge, color="gray", linewidth=0.6)
            axis.set_ylim(*panel["ylim"])
        axis.set_title(panel["title"], fontsize=10)
        axis.set_ylabel(panel["ylabel"])
    fig.suptitle("Every quiz run: dots are runs, bars are means, the green band is the answer", fontsize=12)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig
