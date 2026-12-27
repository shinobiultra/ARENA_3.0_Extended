# %%


MAIN = __name__ == "__main__"

# %%

import copy
import itertools
import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Image, display

chapter = "chapter5_modern_architectures"
section = "part2_mixture_of_experts"
root_dir = Path(__file__).resolve().parents[3]
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_mixture_of_experts.tests as tests
from part2_mixture_of_experts.utils import (
    PLANTED_OPERATION_DIMS,
    FACTORIAL_CONDITIONS,
    ROAD_CONDITIONS,
    sequence_signatures,
    operation_rows,
    BOS_TOKEN,
    REGIME_TOKEN_OFFSET,
    DATA_TOKEN_OFFSET,
    REGIME_NAMES,
    VALUE_COUNT,
    VOCAB_SIZE,
    TASK_EVALUATOR_SUPPORT,
    TASK_CHANCE_ACCURACY,
    prefix_only_operation_accuracy,
    RouterOutput,
    CapacityState,
    MoEForwardOutput,
    MoEConfig,
    ModelOutput,
    TrainingConfig,
    TrainingTrace,
    MixedSequenceStreams,
    AblationLossMap,
    CausalSelfAttention,
    sinusoidal_position_table,
    next_token_accuracy,
    normalized_router_entropy,
    normalized_load_entropy,
    router_logit_rms,
    router_log_partition_rms,
    build_disjoint_mixed_streams,
    DenseTransformerBlock,
    DenseTransformer,
    train_dense_model,
    routing_by_regime,
    evaluate_sparse,
    count_parameters,
    clone_factorial_models,
    use_block_class,
    plot_four_conditions,
    plot_routing_and_damage,
    plot_learned_shortcut,
)

if MAIN:
    t.set_num_threads(1)  # the toy models are so small that extra threads only slow them down
device = t.device("cpu")
if MAIN:
    print(f"PyTorch {t.__version__}; toy device = {device} (Part 5 uses a GPU if there is one)")

# %%

def topk_router(router_logits: t.Tensor, top_k: int) -> RouterOutput:
    """Softmax router with portable ties and paper-faithful Switch top-1 gates.

    Equal affinities are resolved by the lower expert index. Switch top-1 uses
    the selected probability directly, so the task loss has an ordinary router
    gradient. For ``top_k > 1`` the retained probabilities are normalized over
    the selected experts, matching this section's explicit top-k convention.
    """

    if router_logits.ndim != 2:
        raise ValueError("router_logits must have shape (tokens, experts).")
    if not 1 <= top_k <= router_logits.shape[-1]:
        raise ValueError("top_k must lie between one and the number of experts.")
    probabilities = router_logits.softmax(dim=-1)
    ranked_indices = t.argsort(router_logits, dim=-1, descending=True, stable=True)
    topk_indices = ranked_indices[:, :top_k]
    topk_affinities = probabilities.gather(-1, topk_indices)
    if top_k == 1:
        topk_gates = topk_affinities
    else:
        topk_gates = topk_affinities / topk_affinities.sum(dim=-1, keepdim=True)
    return RouterOutput(
        router_logits,
        probabilities,
        topk_indices,
        topk_affinities,
        topk_gates,
    )

if MAIN:
    tests.test_topk_router_exact(topk_router)
if MAIN:
    tests.test_topk_router_ties_are_portable_and_switch_top1_has_task_gradient(topk_router)

# %%

def compute_capacity_state(
    topk_indices: t.Tensor,
    topk_affinities: t.Tensor,
    n_experts: int,
    capacity_factor: float | None,
    token_mask: t.Tensor | None = None,
) -> CapacityState:
    """Assign bounded slots independently per sequence and left-to-right.

    A token competes only with earlier assignments from its own sequence. Each
    sequence gets a fixed quota from its structural active-token mask, and
    assignments are admitted left-to-right. Future token identities and
    unrelated batch rows therefore cannot change an earlier decision. A 2D
    input is treated as one sequence; decoder calls use 3D inputs. ``None`` or
    infinity disables dropping while preserving the ledger.
    """

    if topk_indices.shape != topk_affinities.shape or topk_indices.ndim not in (2, 3):
        raise ValueError(
            "indices and affinities must share shape (sequence, top_k) or "
            "(batch, sequence, top_k)."
        )
    squeeze_batch = topk_indices.ndim == 2
    if squeeze_batch:
        topk_indices = topk_indices.unsqueeze(0)
        topk_affinities = topk_affinities.unsqueeze(0)
    batch, sequence, top_k = topk_indices.shape
    if token_mask is None:
        token_mask = t.ones((batch, sequence), dtype=t.bool, device=topk_indices.device)
    elif squeeze_batch and token_mask.ndim == 1:
        token_mask = token_mask.unsqueeze(0)
    if token_mask.shape != (batch, sequence):
        raise ValueError("token_mask must match the batch and sequence axes.")
    if capacity_factor is not None and capacity_factor <= 0:
        raise ValueError("capacity_factor must be positive or None.")

    del topk_affinities  # Decoder admission order never depends on affinity.
    slot_indices = t.full_like(topk_indices, -1)
    requested_counts = t.zeros(n_experts, dtype=t.long, device=topk_indices.device)
    kept_counts = t.zeros_like(requested_counts)
    max_capacity = 0
    unbounded = capacity_factor is None or math.isinf(capacity_factor)
    for row in range(batch):
        active_assignments = int(token_mask[row].sum().item()) * top_k
        row_capacity = (
            active_assignments
            if unbounded
            else math.ceil(capacity_factor * active_assignments / n_experts)
        )
        max_capacity = max(max_capacity, row_capacity)
        row_kept = t.zeros(n_experts, dtype=t.long, device=topk_indices.device)
        for position in range(sequence):
            if not bool(token_mask[row, position]):
                continue
            for rank in range(top_k):
                expert = int(topk_indices[row, position, rank])
                requested_counts[expert] += 1
                if unbounded or int(row_kept[expert]) < row_capacity:
                    slot_indices[row, position, rank] = row_kept[expert]
                    row_kept[expert] += 1
                    kept_counts[expert] += 1

    keep_mask = slot_indices.ge(0)
    requested_total = int(requested_counts.sum().item())
    kept_total = int(kept_counts.sum().item())
    dropped_count = requested_total - kept_total
    dropped_fraction = 0.0 if requested_total == 0 else dropped_count / requested_total
    if squeeze_batch:
        slot_indices = slot_indices.squeeze(0)
        keep_mask = keep_mask.squeeze(0)
    return CapacityState(
        capacity=max_capacity,
        slot_indices=slot_indices,
        keep_mask=keep_mask,
        requested_counts=requested_counts,
        kept_counts=kept_counts,
        dropped_count=dropped_count,
        dropped_fraction=dropped_fraction,
    )

if MAIN:
    tests.test_capacity_ledger_exact(compute_capacity_state)
if MAIN:
    tests.test_capacity_is_left_to_right_and_handles_partial_masked_and_empty_batches(compute_capacity_state)
if MAIN:
    tests.test_capacity_is_prefix_and_batch_invariant(compute_capacity_state)

# %%

def dispatch_tokens(
    token_activations: t.Tensor,
    topk_indices: t.Tensor,
    capacity: CapacityState,
    n_experts: int,
) -> t.Tensor:
    """Pack activations into independent per-sequence expert buffers."""

    squeeze_batch = token_activations.ndim == 2
    if squeeze_batch:
        token_activations = token_activations.unsqueeze(0)
        topk_indices = topk_indices.unsqueeze(0)
        keep_mask = capacity.keep_mask.unsqueeze(0)
        slot_indices = capacity.slot_indices.unsqueeze(0)
    elif token_activations.ndim == 3:
        keep_mask = capacity.keep_mask
        slot_indices = capacity.slot_indices
    else:
        raise ValueError(
            "token_activations must have shape (sequence, d_model) or "
            "(batch, sequence, d_model)."
        )
    if topk_indices.shape[:2] != token_activations.shape[:2]:
        raise ValueError("router and activation batch/sequence axes do not match.")
    batch, _, d_model = token_activations.shape
    dispatched = token_activations.new_zeros(
        batch,
        n_experts,
        capacity.capacity,
        d_model,
    )
    rows, positions, ranks = t.nonzero(keep_mask, as_tuple=True)
    experts = topk_indices[rows, positions, ranks]
    slots = slot_indices[rows, positions, ranks]
    dispatched[rows, experts, slots] = token_activations[rows, positions]
    return dispatched.squeeze(0) if squeeze_batch else dispatched


def combine_expert_outputs(
    expert_outputs: t.Tensor,
    topk_indices: t.Tensor,
    topk_gates: t.Tensor,
    capacity: CapacityState,
) -> tuple[t.Tensor, t.Tensor]:
    """Scatter weighted expert outputs back to independent sequences."""

    squeeze_batch = topk_indices.ndim == 2
    if squeeze_batch:
        expert_outputs = expert_outputs.unsqueeze(0)
        topk_indices = topk_indices.unsqueeze(0)
        topk_gates = topk_gates.unsqueeze(0)
        keep_mask = capacity.keep_mask.unsqueeze(0)
        slot_indices = capacity.slot_indices.unsqueeze(0)
    elif topk_indices.ndim == 3 and expert_outputs.ndim == 4:
        keep_mask = capacity.keep_mask
        slot_indices = capacity.slot_indices
    else:
        raise ValueError("batched router and expert tensors must have compatible ranks.")
    batch, sequence, _ = topk_indices.shape
    d_model = expert_outputs.shape[-1]
    combined = expert_outputs.new_zeros(batch * sequence, d_model)
    combined_weight = expert_outputs.new_zeros(batch * sequence)
    rows, positions, ranks = t.nonzero(keep_mask, as_tuple=True)
    experts = topk_indices[rows, positions, ranks]
    slots = slot_indices[rows, positions, ranks]
    gates = topk_gates[rows, positions, ranks]
    token_ids = rows * sequence + positions
    selected = expert_outputs[rows, experts, slots] * gates[:, None]
    combined.index_add_(0, token_ids, selected)
    combined_weight.index_add_(0, token_ids, gates)
    combined = combined.reshape(batch, sequence, d_model)
    combined_weight = combined_weight.reshape(batch, sequence)
    if squeeze_batch:
        return combined.squeeze(0), combined_weight.squeeze(0)
    return combined, combined_weight

if MAIN:
    tests.test_dispatch_and_combine_manual(dispatch_tokens, combine_expert_outputs)
if MAIN:
    tests.test_dispatch_and_combine_preserve_activation_and_gate_gradients(dispatch_tokens, combine_expert_outputs)

# %%

class ExpertMLPs(nn.Module):
    """A bank of independent two-layer GELU experts."""

    def __init__(self, n_experts: int, d_model: int, d_expert: int):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_expert),
                    nn.GELU(),
                    nn.Linear(d_expert, d_model),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, dispatched: t.Tensor) -> t.Tensor:
        if dispatched.ndim == 3 and dispatched.shape[0] == len(self.experts):
            return t.stack([expert(dispatched[index]) for index, expert in enumerate(self.experts)])
        if dispatched.ndim == 4 and dispatched.shape[1] == len(self.experts):
            return t.stack(
                [expert(dispatched[:, index]) for index, expert in enumerate(self.experts)],
                dim=1,
            )
        raise ValueError(
            "The dispatched tensor must have shape (experts, capacity, d_model) "
            "or (batch, experts, capacity, d_model)."
        )

if MAIN:
    tests.test_expert_mlps_are_independent_and_differentiable(ExpertMLPs)

# %%

def load_balancing_loss(
    router_probabilities: t.Tensor,
    topk_indices: t.Tensor,
    token_mask: t.Tensor | None = None,
) -> t.Tensor:
    """Switch-style product of soft importance and hard assignment frequency."""

    if router_probabilities.ndim != 2 or topk_indices.ndim != 2:
        raise ValueError("router inputs must have shapes (tokens, experts) and (tokens, top_k).")
    n_tokens, n_experts = router_probabilities.shape
    if token_mask is None:
        token_mask = t.ones(n_tokens, dtype=t.bool, device=router_probabilities.device)
    probabilities = router_probabilities[token_mask]
    assignments = topk_indices[token_mask]
    if probabilities.numel() == 0:
        return router_probabilities.sum() * 0
    importance = probabilities.mean(dim=0)
    load = F.one_hot(assignments, num_classes=n_experts).float().mean(dim=(0, 1))
    return n_experts * (importance * load.detach()).sum()


def router_z_loss(router_logits: t.Tensor, token_mask: t.Tensor | None = None) -> t.Tensor:
    """Penalize large router log-partition values without changing routing semantics."""

    if token_mask is None:
        token_mask = t.ones(router_logits.shape[0], dtype=t.bool, device=router_logits.device)
    active = router_logits[token_mask]
    if active.numel() == 0:
        return router_logits.sum() * 0
    return t.logsumexp(active, dim=-1).square().mean()

if MAIN:
    tests.test_router_losses_have_semantic_controls(load_balancing_loss, router_z_loss)

# %%

class SparseMoE(nn.Module):
    """Top-k sparse expert layer with explicit dispatch and capacity accounting."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.router = nn.Linear(config.d_model, config.n_experts)
        self.expert_mlps = ExpertMLPs(config.n_experts, config.d_model, config.d_expert)
        with t.no_grad():
            self.router.bias.zero_()
            self.router.bias[0] = config.router_bias_init

    def forward(
        self,
        hidden: t.Tensor,
        *,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> MoEForwardOutput:
        batch, sequence, d_model = hidden.shape
        flat_hidden = hidden.reshape(batch * sequence, d_model)
        flat_mask = None if token_mask is None else token_mask.reshape(-1).bool()
        logits = self.router(flat_hidden)
        route = topk_router(logits, self.config.top_k)
        factor = self.config.capacity_factor if capacity_factor is None else capacity_factor
        routed_indices = route.topk_indices.reshape(batch, sequence, -1)
        routed_affinities = route.topk_affinities.reshape(batch, sequence, -1)
        ledger = compute_capacity_state(
            routed_indices,
            routed_affinities,
            self.config.n_experts,
            factor,
            None if flat_mask is None else flat_mask.reshape(batch, sequence),
        )
        dispatched = dispatch_tokens(hidden, routed_indices, ledger, self.config.n_experts)
        expert_outputs = self.expert_mlps(dispatched)
        for expert in ablate_experts:
            if not 0 <= expert < self.config.n_experts:
                raise ValueError("An ablated expert index is outside the expert range.")
            expert_outputs[:, expert] = 0  # (batch, experts, capacity, d_model): the expert axis is 1, not 0
        combined, combined_weight = combine_expert_outputs(
            expert_outputs,
            routed_indices,
            route.topk_gates.reshape(batch, sequence, -1),
            ledger,
        )
        return MoEForwardOutput(
            output=combined,
            router=RouterOutput(
                route.logits.reshape(batch, sequence, -1),
                route.probabilities.reshape(batch, sequence, -1),
                route.topk_indices.reshape(batch, sequence, -1),
                route.topk_affinities.reshape(batch, sequence, -1),
                route.topk_gates.reshape(batch, sequence, -1),
            ),
            capacity=ledger,
            combined_weight=combined_weight,
            load_balancing_loss=load_balancing_loss(route.probabilities, route.topk_indices, flat_mask),
            router_z_loss=router_z_loss(route.logits, flat_mask),
        )

if MAIN:
    tests.test_sparse_moe_matches_unbounded_bruteforce(SparseMoE)
if MAIN:
    tests.test_capacity_drop_accounting_is_visible(SparseMoE)
if MAIN:
    tests.test_sparse_moe_ignores_masked_tokens(SparseMoE)
if MAIN:
    tests.test_ablating_an_expert_removes_only_that_experts_tokens(SparseMoE)
if MAIN:
    tests.test_top1_sparse_moe_language_path_reaches_router(SparseMoE)

if MAIN:
    overflow_demo = SparseMoE(
        MoEConfig(d_model=8, n_heads=2, d_expert=12, router_bias_init=20)
    ).eval()
if MAIN:
    overflow_output = overflow_demo(t.zeros(2, 6, 8), capacity_factor=1.0)
if MAIN:
    print({
        "top1_experts": overflow_output.router.topk_indices[..., 0].tolist(),
        "requested_counts": overflow_output.capacity.requested_counts.tolist(),
        "kept_counts": overflow_output.capacity.kept_counts.tolist(),
        "dropped_count": overflow_output.capacity.dropped_count,
        "combined_weight": overflow_output.combined_weight.tolist(),
    })

# %%

class MoETransformerBlock(nn.Module):
    def __init__(self, config: MoEConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.moe_norm = nn.LayerNorm(config.d_model)
        self.moe = SparseMoE(config)

    def forward(
        self,
        hidden: t.Tensor,
        *,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, MoEForwardOutput]:
        attention_output, _ = self.attention(self.attention_norm(hidden))
        hidden = hidden + attention_output
        moe_output = self.moe(
            self.moe_norm(hidden),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, moe_output


class SparseMoETransformer(nn.Module):
    """A decoder-only transformer whose FFNs are sparse MoE layers."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding.from_pretrained(
            sinusoidal_position_table(config.max_seq_len, config.d_model), freeze=True
        )
        self.blocks = nn.ModuleList([MoETransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
        moe_token_mask: t.Tensor | None = None,
    ) -> ModelOutput:
        positions = t.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        moe_outputs = []
        for block in self.blocks:
            hidden, moe_output = block(
                hidden, token_mask=moe_token_mask, capacity_factor=capacity_factor, ablate_experts=ablate_experts
            )
            moe_outputs.append(moe_output)
        return ModelOutput(self.lm_head(self.final_norm(hidden)), tuple(moe_outputs))

if MAIN:
    tests.test_moe_transformer_block_shapes(MoETransformerBlock)
    tests.test_causal_attention_has_no_future_leakage(CausalSelfAttention)
    tests.test_complete_model_uses_positions_and_passes_every_argument(SparseMoETransformer)
    tests.test_finite_capacity_decoder_has_prefix_and_batch_invariance(SparseMoETransformer)

# %%

def regime_transition(regime: t.Tensor, value: t.Tensor, modulus: int = 5) -> t.Tensor:
    """Three exact transition rules used by the controlled language task."""

    return t.where(
        regime.eq(0),
        value,
        t.where(regime.eq(1), value + 1, value - 1),
    ).remainder(modulus)


def make_regime_sequences(
    regimes: t.Tensor,
    starts: t.Tensor,
    n_data_tokens: int,
    modulus: int = 5,
) -> t.Tensor:
    """Create ``BOS, x0, REGIME, x1, REGIME, ...`` instruction streams.

    The prediction after each regime token is the transition result. Repeating
    the operation token makes the expert decision observable at the position
    where its output is graded, rather than letting routing correlate with the
    numeric value tokens by accident.
    """

    if starts.ndim != 1 or regimes.shape[0] != starts.shape[0] or regimes.ndim not in (1, 2):
        raise ValueError("regimes must be (batch,) or (batch, transitions), matching starts.")
    if bool(((regimes < 0) | (regimes >= len(REGIME_NAMES))).any()):
        raise ValueError("regimes must be in {0, 1, 2}.")
    if regimes.ndim == 1:
        operations = regimes[:, None].expand(-1, n_data_tokens - 1)
    else:
        if regimes.shape[1] != n_data_tokens - 1:
            raise ValueError("A mixed regime stream needs one operation per transition.")
        operations = regimes
    values = [starts.remainder(modulus)]
    for position in range(n_data_tokens - 1):
        values.append(regime_transition(operations[:, position], values[-1], modulus))
    data = t.stack(values, dim=1) + DATA_TOKEN_OFFSET
    sequence = t.empty(
        starts.numel(),
        2 * n_data_tokens,
        dtype=t.long,
        device=regimes.device,
    )
    sequence[:, 0] = BOS_TOKEN
    sequence[:, 1] = data[:, 0]
    if n_data_tokens > 1:
        sequence[:, 2::2] = operations + REGIME_TOKEN_OFFSET
        sequence[:, 3::2] = data[:, 1:]
    return sequence


def next_token_loss(logits: t.Tensor, sequences: t.Tensor) -> t.Tensor:
    """Cross entropy on data-token targets; the regime-token target is excluded."""

    if logits.shape[:2] != (sequences.shape[0], sequences.shape[1] - 1):
        raise ValueError("logits must correspond to sequences[:, :-1].")
    targets = sequences[:, 1:]
    input_tokens = sequences[:, :-1]
    mask = input_tokens[0].ge(REGIME_TOKEN_OFFSET) & input_tokens[0].lt(DATA_TOKEN_OFFSET)
    if not t.equal(
        input_tokens.ge(REGIME_TOKEN_OFFSET) & input_tokens.lt(DATA_TOKEN_OFFSET),
        mask[None].expand_as(input_tokens),
    ):
        raise ValueError("All rows must share regime-token positions for batched grading.")
    return F.cross_entropy(logits[:, mask].reshape(-1, logits.shape[-1]), targets[:, mask].reshape(-1))

if MAIN:
    tests.test_regime_dataset_is_exact_and_causal(make_regime_sequences)
if MAIN:
    tests.test_next_token_objective_grades_only_operations(next_token_loss)
if MAIN:
    tests.test_chance_baselines_match_evaluator_support()

# %%

if MAIN:
    t.manual_seed(0)
    first_model = SparseMoETransformer(MoEConfig()).to(device)
    first_config = TrainingConfig(steps=180, seed=0)
    first_streams = build_disjoint_mixed_streams(first_config, seed=0, device=device, make_sequences=make_regime_sequences)
    optimizer = t.optim.AdamW(first_model.parameters(), lr=first_config.learning_rate)

    def operation_mask(inputs: t.Tensor) -> t.Tensor:
        return inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)

    def show_answers(title: str) -> None:
        new_streams = first_streams.dev_sequences
        inputs = new_streams[:, :-1]
        with t.inference_mode():
            logits = first_model(inputs, moe_token_mask=operation_mask(inputs)).logits
        answers = (logits[0].argmax(dim=-1) - DATA_TOKEN_OFFSET)[operation_mask(inputs)[0]].tolist()
        shown = "".join(f"{answer if answer >= 0 else 'op':>6}" for answer in answers)  # "op": an operation token, not a value
        print(f"{title:>16}{shown}   {next_token_accuracy(logits, new_streams):.1%} right on all new streams")

    example_stream = first_streams.dev_sequences[0].tolist()
    print(f"one new stream, start value {example_stream[1] - DATA_TOKEN_OFFSET}")
    print(f"{'operation':>16}" + "".join(f"{REGIME_NAMES[token - REGIME_TOKEN_OFFSET][:4]:>6}" for token in example_stream[2::2]))
    print(f"{'right answer':>16}" + "".join(f"{token - DATA_TOKEN_OFFSET:>6}" for token in example_stream[3::2]))
    show_answers("before training")
    for sequences in first_streams.train_batches:
        inputs = sequences[:, :-1]
        output = first_model(inputs, moe_token_mask=operation_mask(inputs))
        loss = next_token_loss(output.logits, sequences) + 0.2 * output.moe_outputs[0].load_balancing_loss
        optimizer.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(first_model.parameters(), 1.0)
        optimizer.step()
    show_answers("after training")

# %%

def next_token_loss_by_regime(logits: t.Tensor, sequences: t.Tensor) -> t.Tensor:
    """Mean cross-entropy at the copy, successor and predecessor tokens, shape (3,)."""

    inputs, targets = sequences[:, :-1], sequences[:, 1:]
    losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    labels = inputs - REGIME_TOKEN_OFFSET
    values = []
    for regime in range(len(REGIME_NAMES)):
        mask = labels.eq(regime)
        if not bool(mask.any()):
            raise ValueError(f"No {REGIME_NAMES[regime]} events are present in this evaluation stream.")
        values.append(losses[mask].mean())
    return t.stack(values)


@t.inference_mode()
def expert_ablation_loss_map(
    model: SparseMoETransformer,
    sequences: t.Tensor,
    capacity_factor: float | None = None,
) -> AblationLossMap:
    """Loss change per (operation, removed expert), all at one capacity: the model's own unless given."""

    factor = model.config.capacity_factor if capacity_factor is None else capacity_factor
    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)

    def loss(ablate_experts=()):
        logits = model(inputs, capacity_factor=factor, ablate_experts=ablate_experts, moe_token_mask=mask).logits
        return next_token_loss_by_regime(logits, sequences)

    intact = loss()
    change = t.stack([loss((expert,)) - intact for expert in range(model.config.n_experts)], dim=1)
    return AblationLossMap(intact, change)

if MAIN:
    tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(next_token_loss_by_regime)
if MAIN:
    tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(expert_ablation_loss_map)

# %%

if MAIN:
    tests.test_disjoint_streams_are_unique_and_genuinely_mixed()
if MAIN:
    tests.test_factorial_models_clone_identical_sparse_initialization_and_align_dense()

# %%

def train_sparse_model(
    model: SparseMoETransformer,
    config: TrainingConfig,
    *,
    aux_coefficient: float,
    z_coefficient: float,
    device: t.device,
    train_batches: t.Tensor,
    dev_sequences: t.Tensor,
    loss_fn=None,  # a task loss (logits, sequences, kept) to use instead of next_token_loss
    offline_experts: Iterable[int] = (),  # experts that return zeros during training
    probe=None,  # called as probe(step) every `probe_every` steps
    probe_every: int = 10,
) -> TrainingTrace:
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    if train_batches.shape[:2] != (config.steps, config.batch_size):
        raise ValueError("train_batches must have shape (steps, batch_size, sequence).")
    trace_steps, losses, accuracies, soft_entropies, hard_entropies, dropped, log_partition_rms = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    training_requests = training_drops = 0
    for step in range(1, config.steps + 1):
        sequences = train_batches[step - 1]
        inputs = sequences[:, :-1]
        moe_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
        output = model(
            inputs,
            capacity_factor=model.config.capacity_factor,
            ablate_experts=offline_experts,
            moe_token_mask=moe_mask,
        )
        for item in output.moe_outputs:
            training_requests += int(item.capacity.requested_counts.sum())
            training_drops += item.capacity.dropped_count
        if loss_fn is None:
            language_loss = next_token_loss(output.logits, sequences)
        else:
            kept = output.moe_outputs[-1].capacity.keep_mask.any(dim=-1)  # the tokens an expert had room for
            language_loss = loss_fn(output.logits, sequences, kept)
        aux = t.stack([item.load_balancing_loss for item in output.moe_outputs]).mean()
        z_loss = t.stack([item.router_z_loss for item in output.moe_outputs]).mean()
        loss = language_loss + aux_coefficient * aux + z_coefficient * z_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % config.eval_every == 0 or step == config.steps:
            model.eval()
            with t.no_grad():
                eval_inputs = dev_sequences[:, :-1]
                eval_mask = eval_inputs.ge(REGIME_TOKEN_OFFSET) & eval_inputs.lt(DATA_TOKEN_OFFSET)
                eval_output = model(
                    eval_inputs,
                    capacity_factor=model.config.capacity_factor,
                    moe_token_mask=eval_mask,
                )
            trace_steps.append(step)
            losses.append(float(language_loss.detach().item()))
            accuracies.append(next_token_accuracy(eval_output.logits, dev_sequences))
            soft_entropies.append(
                normalized_router_entropy(eval_output.moe_outputs[-1].router.probabilities, eval_mask)
            )
            hard_entropies.append(
                normalized_load_entropy(eval_output.moe_outputs[-1].capacity.requested_counts)
            )
            dropped.append(eval_output.moe_outputs[-1].capacity.dropped_fraction)
            log_partition_rms.append(
                router_log_partition_rms(eval_output.moe_outputs[-1].router.logits, eval_mask)
            )
            model.train()
        if probe is not None and step % probe_every == 0:
            model.eval()
            probe(step)
            model.train()
    model.eval()
    return TrainingTrace(
        tuple(trace_steps),
        tuple(losses),
        tuple(accuracies),
        tuple(soft_entropies),
        tuple(hard_entropies),
        tuple(dropped),
        tuple(log_partition_rms),
        training_drops / max(training_requests, 1),
    )

# %%

FACTORIAL_COEFFICIENTS = {
    "aux+z": (0.2, 1e-3),
    "aux-only": (0.2, 0.0),
    "z-only": (0.0, 1e-3),
    "neither": (0.0, 0.0),
}


def run_factorial_experiment(seeds: Sequence[int] = (7, 19, 31), steps: int = 180) -> dict:
    """Train the four aux/z conditions and the dense control per seed, and measure them at one capacity."""

    rows, balanced, favourite_shares = [], [], []
    example = {}
    for seed in seeds:
        training = TrainingConfig(steps=steps, seed=seed)
        streams = build_disjoint_mixed_streams(training, seed=seed, device=device, make_sequences=make_regime_sequences)
        sparse_models, dense = clone_factorial_models(MoEConfig(), seed=seed, model_class=SparseMoETransformer)
        final_inputs = streams.final_test_sequences[:, :-1]
        final_mask = final_inputs.ge(REGIME_TOKEN_OFFSET) & final_inputs.lt(DATA_TOKEN_OFFSET)
        measured = {}
        for name, model in sparse_models.items():
            aux_coefficient, z_coefficient = FACTORIAL_COEFFICIENTS[name]
            train_sparse_model(
                model,
                training,
                aux_coefficient=aux_coefficient,
                z_coefficient=z_coefficient,
                device=device,
                train_batches=streams.train_batches,
                dev_sequences=streams.dev_sequences,
            )
            capacity = model.config.capacity_factor
            accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=capacity)
            ablation = expert_ablation_loss_map(model, streams.final_test_sequences)  # the same capacity as accuracy
            measured[name] = {
                "accuracy": accuracy,
                "load_entropy": normalized_load_entropy(moe_output.capacity.requested_counts),
                "dropped_fraction": moe_output.capacity.dropped_fraction,
                "log_partition_rms": router_log_partition_rms(moe_output.router.logits, final_mask),
                "own_expert_loss_change": float(ablation.loss_change.sum(dim=1).mean()),
            }
            rows.append({"seed": seed, "condition": name, **measured[name]})
            if name == "aux+z":  # each operation's favourite expert: what share of its tokens does it get?
                favourite_shares.append((seed, routing_by_regime(model, streams.dev_sequences).max(dim=1).values.tolist()))
            if seed == seeds[0] and name == "aux+z":
                example = {
                    "dev_routing": routing_by_regime(model, streams.dev_sequences),
                    "intact_loss": ablation.intact_loss,
                    "loss_change": ablation.loss_change,
                }
        train_dense_model(
            dense,
            training,
            device=device,
            loss_fn=next_token_loss,
            train_batches=streams.train_batches,
            dev_sequences=streams.dev_sequences,
        )
        with t.no_grad():
            dense_accuracy = next_token_accuracy(dense(final_inputs, final_mask), streams.final_test_sequences)
        rows.append({"seed": seed, "condition": "dense", "accuracy": dense_accuracy})
        balanced.append((seed, sparse_models["aux+z"], streams))  # kept for the Bonus
    return {"rows": rows, "balanced": balanced, "example": example, "favourite_shares": favourite_shares}

# %%

if MAIN:
    factorial_started = time.perf_counter()
    factorial = run_factorial_experiment(seeds=(7, 19, 31))
    print(f"CPU wall time: {time.perf_counter() - factorial_started:.1f}s")
    columns = ("accuracy", "load_entropy", "dropped_fraction", "log_partition_rms", "own_expert_loss_change")
    print(f"{'condition':>10s}" + "".join(f"{c:>24s}" for c in columns))
    for name in (*FACTORIAL_CONDITIONS, "dense"):
        cells = []
        for column in columns:
            values = [row[column] for row in factorial["rows"] if row["condition"] == name and column in row]
            cells.append(f"{np.mean(values):>24.3f}" if values else f"{'-':>24s}")
        print(f"{name:>10s}" + "".join(cells))
    print("aux+z, seed 7, dev routing by operation (rows copy/successor/predecessor, columns experts):\n", factorial["example"]["dev_routing"])
    print("aux+z, seed 7, loss change on final data when each expert (column) is removed:\n", factorial["example"]["loss_change"])
    copy_loss, copy_change = (float(factorial["example"][key][index]) for key, index in (("intact_loss", 0), ("loss_change", (0, 0))))
    print(f"removing expert 0 from that model raises the copy loss by {copy_change:+.4f} nats: the right answer keeps {math.exp(-copy_change):.1%} "
          f"of its probability,\n  {math.exp(-copy_loss):.3f} with all experts and {math.exp(-copy_loss - copy_change):.3f} without expert 0 (geometric mean over the copy tokens)")
    for seed, shares in factorial["favourite_shares"]:
        print(f"aux+z, seed {seed}: share of copy/successor/predecessor tokens at that operation's favourite expert {[round(v, 2) for v in shares]}")
    conditions_figure = plot_four_conditions(
        factorial["rows"], root_dir / chapter / "exercises" / section / "media" / "four_conditions.png"
    )
    plt.show()

# %%

class ClosedRoadBlock(MoETransformerBlock):
    """Attention informs the experts but never writes to the residual stream."""

    def forward(
        self,
        hidden: t.Tensor,
        *,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, MoEForwardOutput]:
        attention_output, _ = self.attention(self.attention_norm(hidden))
        moe_output = self.moe(
            self.moe_norm(hidden + attention_output),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, moe_output

if MAIN:
    tests.test_closed_road_block_sends_attention_only_to_the_experts(ClosedRoadBlock)

# %%

def plant_operation_router(model: SparseMoETransformer) -> SparseMoETransformer:
    """Hand-set the embeddings of the operation tokens and a router that reads them."""

    router = model.blocks[0].moe.router
    with t.no_grad():
        router.weight.zero_()
        router.bias.zero_()
        for operation, dim in enumerate(PLANTED_OPERATION_DIMS):
            token = REGIME_TOKEN_OFFSET + operation
            model.token_embedding.weight[token] = 0
            model.token_embedding.weight[token, dim] = 5.0
            router.weight[operation, dim] = 10.0
    return model

if MAIN:
    tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(plant_operation_router)

# %%

def build_road_model(
    seed: int, *, routing: str, road: str, capacity_factor: float = 1.0, steps: int = 180
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """An untrained cell of the 2 x 2, and its data: a learned or planted router, behind an open or closed attention road."""

    if routing not in ("learned", "planted") or road not in ("open", "closed"):
        raise ValueError("routing is 'learned' or 'planted'; road is 'open' or 'closed'.")
    t.manual_seed(seed)
    model = SparseMoETransformer(MoEConfig(capacity_factor=capacity_factor, router_bias_init=0.0))
    random_router = copy.deepcopy(model.blocks[0].moe.router.state_dict())
    plant_operation_router(model)  # both routings get the same operation-token embeddings
    if routing == "learned":
        model.blocks[0].moe.router.load_state_dict(random_router)  # back to its random start; it trains
    else:
        model.blocks[0].moe.router.requires_grad_(False)  # the hand-set router stays as planted
    if road == "closed":
        use_block_class(model, ClosedRoadBlock)
    training = TrainingConfig(steps=steps, seed=seed)
    streams = build_disjoint_mixed_streams(training, seed=seed, device=device, make_sequences=make_regime_sequences)
    return model.to(device), streams


def train_road_condition(
    seed: int,
    *,
    routing: str,
    road: str,
    capacity_factor: float = 1.0,
    steps: int = 180,
    aux_coefficient: float = 0.2,
) -> tuple[SparseMoETransformer, MixedSequenceStreams]:
    """Build one cell of the 2 x 2 and train it."""

    model, streams = build_road_model(seed, routing=routing, road=road, capacity_factor=capacity_factor, steps=steps)
    trace = train_sparse_model(
        model,
        TrainingConfig(steps=steps, seed=seed),
        aux_coefficient=aux_coefficient,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches,
        dev_sequences=streams.dev_sequences,
    )
    model.training_dropped_fraction = trace.training_dropped_fraction
    return model, streams


def measure_road_model(
    model: SparseMoETransformer, streams: MixedSequenceStreams, capacity_factor: float | None = None
) -> dict:
    """Routing on dev data; ablation, accuracy and the no-expert control on final data, at one capacity (the model's)."""

    capacity = model.config.capacity_factor if capacity_factor is None else capacity_factor
    ablation = expert_ablation_loss_map(model, streams.final_test_sequences, capacity_factor=capacity)
    routing = routing_by_regime(model, streams.dev_sequences)
    accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=capacity)
    no_expert_accuracy, _ = evaluate_sparse(
        model, streams.final_test_sequences, capacity_factor=capacity, ablate_experts=range(model.config.n_experts)
    )
    return {
        "routing": routing,
        "loss_change": ablation.loss_change,
        "busiest_is_most_damaging": int(routing.argmax(dim=1).eq(ablation.loss_change.argmax(dim=1)).sum()),
        "own_expert_loss_change": float(ablation.loss_change.sum(dim=1).mean()),
        "accuracy": accuracy,
        "dropped_fraction": moe_output.capacity.dropped_fraction,
        "no_expert_accuracy": no_expert_accuracy,
    }

if MAIN:
    tests.test_planted_specialists_behind_a_closed_road_lose_their_own_operation(train_road_condition)

# %%

if MAIN:
    road_started = time.perf_counter()
    road_results = {condition: [] for condition in ROAD_CONDITIONS}
    for seed in (7, 19, 31):
        for routing, road in ROAD_CONDITIONS:
            road_model, road_streams = train_road_condition(seed, routing=routing, road=road)
            road_results[(routing, road)].append(measure_road_model(road_model, road_streams))
    print(f"CPU wall time: {time.perf_counter() - road_started:.1f}s")
    for (routing, road), runs in road_results.items():
        print(
            f"{routing:>8s} router, road {road:>6s}: accuracy {[round(r['accuracy'], 3) for r in runs]}, "
            f"own-expert loss change {[round(r['own_expert_loss_change'], 3) for r in runs]}, "
            f"no-expert accuracy {[round(r['no_expert_accuracy'], 3) for r in runs]}, "
            f"dropped {[round(r['dropped_fraction'], 3) for r in runs]}, "
            f"busiest expert is the most damaging: {sum(r['busiest_is_most_damaging'] for r in runs)}/9"
        )
    for routing in ("learned", "planted"):
        paired = [
            closed["own_expert_loss_change"] - opened["own_expert_loss_change"]
            for opened, closed in zip(road_results[(routing, "open")], road_results[(routing, "closed")])
        ]
        print(f"{routing} router, closed minus open, same seed: {[round(d, 3) for d in paired]}")
    for (routing, road), runs in road_results.items():
        print(f"{routing}/{road}, seed 7 routing:\n{runs[0]['routing']}\nloss change:\n{runs[0]['loss_change']}")
    road_figure = plot_routing_and_damage(
        road_results, root_dir / chapter / "exercises" / section / "media" / "routing_and_damage.png"
    )
    plt.show()

# %%

def train_stage(
    model: SparseMoETransformer,
    streams: MixedSequenceStreams,
    seed: int,
    *,
    capacity_factor: float,
    start_step: int = 0,
    steps: int = 180,
    probe_every: int = 10,
    loss_fn=None,
    offline_experts: Iterable[int] = (),
) -> list[dict]:
    """Train on the first `steps` batches at one capacity (with a fresh optimizer); return a row every `probe_every` steps."""

    model.config = replace(model.config, capacity_factor=capacity_factor)
    rows = []

    def probe(step: int) -> None:
        rows.append({
            "step": start_step + step,
            "accuracy": evaluate_sparse(model, streams.final_test_sequences, capacity_factor=math.inf)[0],
            "no_expert_accuracy": accuracy_without_experts(model, streams.final_test_sequences),
            "planted_share": float(routing_by_regime(model, streams.dev_sequences).diagonal().mean()),
        })

    if start_step == 0:
        probe(0)
    train_sparse_model(
        model,
        TrainingConfig(steps=steps, seed=seed),
        aux_coefficient=0.2,
        z_coefficient=0.0,
        device=device,
        train_batches=streams.train_batches[:steps],
        dev_sequences=streams.dev_sequences,
        loss_fn=loss_fn,
        offline_experts=offline_experts,
        probe=probe,
        probe_every=probe_every,
    )
    return rows

# %%

COLORS = {"switch to 1.0": "#d1495b", "control: stays unlimited": "#8a8f98"}


@t.inference_mode()
def accuracy_without_experts(model: SparseMoETransformer, sequences: t.Tensor) -> float:
    """Accuracy with every expert's output removed, at unlimited capacity."""

    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    every_expert = tuple(range(model.config.n_experts))
    logits = model(inputs, capacity_factor=math.inf, ablate_experts=every_expert, moe_token_mask=mask).logits
    return next_token_accuracy(logits, sequences)


def run_capacity_switch(
    seed: int, second_stages: dict[str, dict], steps: int = 180, probe_every: int = 10
) -> dict[str, list[dict]]:
    """One first stage at unlimited capacity, then one second stage per condition, each from the same weights."""

    model, streams = build_road_model(seed, routing="planted", road="open", capacity_factor=math.inf, steps=steps)
    first = train_stage(model, streams, seed, capacity_factor=math.inf, steps=steps, probe_every=probe_every)
    runs = {}
    for name, stage in second_stages.items():
        branch = copy.deepcopy(model)
        runs[name] = first + train_stage(
            branch, streams, seed, start_step=steps, steps=steps, probe_every=probe_every, **stage
        )
    return runs


def plot_capacity_switch(runs: list[dict[str, list[dict]]], ax) -> None:
    """The intact model, its routing, and (per seed and on average) what each condition can do without experts."""

    conditions = list(runs[0])
    steps = [row["step"] for row in runs[0][conditions[0]]]

    def curves(name, key):
        return np.array([[row[key] for row in run[name]] for run in runs])  # (seeds, probes)

    ax.plot(steps, curves(conditions[0], "accuracy").mean(0), color="#222222", linewidth=2.5, label="intact model")
    ax.plot(steps, curves(conditions[0], "planted_share").mean(0), color="#4C78A8", linewidth=2, linestyle=":",
            label="routing: share of tokens sent to their planted expert")
    for name in reversed(conditions):  # the first condition is drawn last, on top
        values = curves(name, "no_expert_accuracy")
        style = "--" if name.startswith("control") else "-"
        ax.plot(steps, values.T, color=COLORS[name], linewidth=0.9, alpha=0.35, linestyle=style)
        ax.plot(steps, values.mean(0), color=COLORS[name], linewidth=3, linestyle=style, label=f"every expert removed; {name}")
    ax.axhline(1 / VALUE_COUNT, color="gray", linewidth=0.8, linestyle="--")
    ax.text(steps[-1], 1 / VALUE_COUNT, " guessing", va="center", fontsize=8, color="gray")
    ax.axvline(steps[-1] / 2, color="gray", linewidth=1)
    ax.set(xlabel="training step", ylabel="accuracy (or share of tokens)", xlim=(0, steps[-1]), ylim=(-0.02, 1.05),
           title="Planted router, open road; second stage starts at the grey line\n(thick: mean over seeds, thin: one seed; all measured at unlimited capacity)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5, frameon=False)


SECOND_STAGES = {
    "switch to 1.0": {"capacity_factor": 1.0},
    "control: stays unlimited": {"capacity_factor": math.inf},
}

if MAIN:
    tests.test_accuracy_without_experts(accuracy_without_experts)
    tests.test_capacity_switch_branches_share_one_first_stage(run_capacity_switch)

# %%

SWITCH_SEEDS = (11, 23, 47, 59, 71)


def print_no_expert_accuracy(runs: list[dict[str, list[dict]]], at_steps: Sequence[int]) -> None:
    for name in runs[0]:
        rows = [{row["step"]: row for row in run[name]} for run in runs]
        for step in at_steps:
            values = [by_step[step]["no_expert_accuracy"] for by_step in rows]
            intact = min(by_step[step]["accuracy"] for by_step in rows)
            planted = np.mean([by_step[step]["planted_share"] for by_step in rows])
            print(f"{name:>36}, step {step:>3}: without experts {np.mean(values):.2f} {[round(v, 2) for v in values]}, "
                  f"intact at least {intact:.3f}, planted share {planted:.2f}")


if MAIN:
    switch_started = time.perf_counter()
    switch_runs = [run_capacity_switch(seed, SECOND_STAGES) for seed in SWITCH_SEEDS]
    print(f"CPU wall time: {time.perf_counter() - switch_started:.1f}s")
    print_no_expert_accuracy(switch_runs, at_steps=(180, 190, 210, 360))
    switch_figure, switch_axis = plt.subplots(figsize=(9.2, 5.2))
    plot_capacity_switch(switch_runs, switch_axis)
    plt.show()

# %%

def served_token_loss(logits: t.Tensor, sequences: t.Tensor, kept: t.Tensor) -> t.Tensor:
    """The task loss over the tokens that got their expert; dropped tokens don't count."""

    return F.cross_entropy(logits[kept], sequences[:, 1:][kept])

if MAIN:
    tests.test_served_token_loss_skips_dropped_tokens(served_token_loss)

if MAIN:
    COLORS["1.0, dropped tokens not in the loss"] = "#2a7f62"
    masked_stage = {"1.0, dropped tokens not in the loss": {"capacity_factor": 1.0, "loss_fn": served_token_loss}}
    masked_runs = [run_capacity_switch(seed, masked_stage) for seed in SWITCH_SEEDS]
    print_no_expert_accuracy(masked_runs, at_steps=(180, 190, 210, 360))
    masked_figure, masked_axis = plt.subplots(figsize=(9.2, 5.2))
    plot_capacity_switch([{**switched, **masked} for switched, masked in zip(switch_runs, masked_runs)], masked_axis)
    plt.show()

# %%

def accuracy_without_attention_write(
    model: SparseMoETransformer, streams: MixedSequenceStreams, capacity_factor: float = math.inf
) -> float:
    """Accuracy of the same trained weights when attention can inform the experts but not write to the residual."""

    rewired = use_block_class(copy.deepcopy(model), ClosedRoadBlock)
    return evaluate_sparse(rewired, streams.final_test_sequences, capacity_factor=capacity_factor)[0]


def run_capacity_sweep(
    seeds: Sequence[int] = (7, 19, 31),
    capacities: Sequence[float] = (0.5, 1.0, 1.5, math.inf),
    routings: Sequence[str] = ("planted", "learned"),
) -> list[dict]:
    """Open-road models trained at each capacity; both ablations at unlimited capacity, and the first also at 1.0."""

    rows = []
    for routing in routings:
        for seed in seeds:
            for capacity in capacities:
                model, streams = train_road_condition(seed, routing=routing, road="open", capacity_factor=capacity)
                unlimited = measure_road_model(model, streams, capacity_factor=math.inf)
                limited = measure_road_model(model, streams, capacity_factor=1.0)
                rows.append({
                    "routing": routing,
                    "seed": seed,
                    "train_capacity": capacity,
                    "dropped_in_training": model.training_dropped_fraction,
                    "own_expert_loss_change": unlimited["own_expert_loss_change"],
                    "no_expert_accuracy": unlimited["no_expert_accuracy"],
                    "no_attention_write_accuracy": accuracy_without_attention_write(model, streams),
                    "own_expert_loss_change_at_1": limited["own_expert_loss_change"],
                })
    return rows


if MAIN:
    sweep_started = time.perf_counter()
    sweep = run_capacity_sweep()
    print(f"CPU wall time: {time.perf_counter() - sweep_started:.1f}s")
    print("one value per seed; 'dropped' is the share of tokens dropped over all training batches")
    print(f"{'':>31}{'own-expert loss change (nats)':<42}{'accuracy at unlimited capacity':<40}")
    print(f"{'router':>8} {'trained at':>10} {'dropped':>8}   {'at unlimited':<21}{'at 1.0':<21}{'experts removed':<21}attention's write removed")
    for routing in ("planted", "learned"):
        for capacity in (0.5, 1.0, 1.5, math.inf):
            chosen = [row for row in sweep if row["routing"] == routing and row["train_capacity"] == capacity]
            cells = [
                " ".join(f"{row[key]:.2f}" for row in chosen)
                for key in ("own_expert_loss_change", "own_expert_loss_change_at_1", "no_expert_accuracy", "no_attention_write_accuracy")
            ]
            dropped = np.mean([row["dropped_in_training"] for row in chosen])
            print(f"{routing:>8} {capacity:>10} {dropped:>8.1%}   " + "".join(f"{cell:<21}" for cell in cells))
    more_learned = run_capacity_sweep(seeds=(1, 2, 3, 4), capacities=(math.inf,), routings=("learned",))
    print("learned router trained at unlimited capacity, four more seeds: experts removed",
          [round(row["no_expert_accuracy"], 2) for row in more_learned],
          "attention's write removed", [round(row["no_attention_write_accuracy"], 2) for row in more_learned])
    shortcut_figure = plot_learned_shortcut(
        sweep, root_dir / chapter / "exercises" / section / "media" / "learned_shortcut.png"
    )
    plt.show()

# %%

if MAIN:
    play_seed, play_routing, play_road, play_aux = 43, "learned", "closed", 0.0
    play_model, play_streams = train_road_condition(play_seed, routing=play_routing, road=play_road, aux_coefficient=play_aux)
    play_measures = measure_road_model(play_model, play_streams)
    print("routing (dev):\n", play_measures["routing"])
    print("loss change when removed (final):\n", play_measures["loss_change"])
    print({k: round(play_measures[k], 3) for k in ("accuracy", "own_expert_loss_change", "no_expert_accuracy")})

# %%

from part2_mixture_of_experts.utils import (
    DOMAINS,
    encode_domains,
    expert_load_entropy,
    load_granite_moe,
    assert_disjoint_texts,
    loss_by_domain,
    make_disjoint_domain_texts,
    moe_block,
    plot_quiz_runs,
)

if MAIN:
    real_device = t.device("cuda" if t.cuda.is_available() else "cpu")
    granite, granite_tokenizer = load_granite_moe(real_device)
    GRANITE_LAYERS = len(granite.model.layers)
    GRANITE_EXPERTS = granite.config.num_local_experts
    GRANITE_TOP_K = granite.config.num_experts_per_tok
    QUIZ_SETS = ("key", "check 1", "check 2")
    TEXT_SETS = make_disjoint_domain_texts(
        ["lesson: choose", "lesson: score"]
        + [f"{name}: {use}" for name in QUIZ_SETS for use in ("choose", "score 1", "score 2", "score 3")],
        n=48,
    )
    assert_disjoint_texts(TEXT_SETS)  # no text is ever used both to choose experts and to score their removal
    domain_texts = TEXT_SETS["lesson: choose"]
    domain_batches = encode_domains(granite_tokenizer, domain_texts, real_device)
    print(f"{GRANITE_LAYERS} layers, {GRANITE_EXPERTS} experts, top-{GRANITE_TOP_K}, on {real_device}")
    print(domain_texts["arithmetic"][0])

# %%

@t.inference_mode()
def router_choices(model, tokens: t.Tensor, layer: int, attention_mask: t.Tensor | None = None) -> t.Tensor:
    """Top-k expert ids, shape (batch, seq, top_k), that the router of `layer` picks for every token."""
    captured = {}

    def hook(module, inputs, output):
        captured["index"] = output[2]

    handle = moe_block(model, layer).router.register_forward_hook(hook)
    try:
        model(tokens, attention_mask=attention_mask)
    finally:
        handle.remove()
    return captured["index"].reshape(tokens.shape[0], tokens.shape[1], -1)


if MAIN:
    tests.test_router_choices(router_choices)

# %%

if MAIN:
    PROBE_LAYER = 12
    domain_choices = {
        d: router_choices(granite, enc.input_ids, PROBE_LAYER, enc.attention_mask)[enc.attention_mask.bool()]
        for d, enc in domain_batches.items()
    }
    usage = t.stack([t.bincount(domain_choices[d].flatten(), minlength=GRANITE_EXPERTS).float() for d in DOMAINS])
    usage_share = (usage / usage.sum(-1, keepdim=True)).cpu()
    entropies = {d: expert_load_entropy(domain_choices[d], GRANITE_EXPERTS) for d in DOMAINS}
    print("load entropy at layer 12:", {d: round(v, 3) for d, v in entropies.items()})

    all_choices = t.cat([domain_choices[d] for d in DOMAINS])
    all_ids = t.cat([domain_batches[d].input_ids[domain_batches[d].attention_mask.bool()] for d in DOMAINS])
    is_digit = t.tensor(
        [granite_tokenizer.decode([i], clean_up_tokenization_spaces=False).strip().isdigit() for i in all_ids.tolist()], device=all_choices.device
    )
    digit_rate = is_digit.float().mean()
    enrichment = t.stack(
        [is_digit[(all_choices == e).any(-1)].float().mean() / digit_rate for e in range(GRANITE_EXPERTS)]
    ).cpu()
    most_used = int(usage.sum(0).argmax())
    print(f"{digit_rate:.0%} of tokens are digits; most digit-enriched experts:",
          [(int(e), round(float(enrichment[e]), 2)) for e in enrichment.argsort(descending=True)[:4]])
    print(f"most used expert overall: {most_used} ({float(usage.sum(0)[most_used] / usage.sum()):.1%} of slots)")

    fig, ax = plt.subplots(figsize=(11, 3))
    width = 0.27
    for k, d in enumerate(DOMAINS):
        ax.bar(np.arange(GRANITE_EXPERTS) + (k - 1) * width, usage_share[k], width,
               label=f"{d} (entropy {entropies[d]:.2f})")
    ax.axhline(1 / GRANITE_EXPERTS, color="gray", linestyle=":", label="even use (1/32)")
    ax.set(xlabel="expert", ylabel="share of routing slots", title="Expert usage at layer 12, by kind of text",
           xticks=range(GRANITE_EXPERTS))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()

# %%

@contextmanager
def ablate_experts(model, layer: int, experts: int | Iterable[int]):
    """Inside the block, the router of `layer` can't choose `experts`: their logits are -inf before top-k."""
    experts = [experts] if isinstance(experts, int) else list(experts)
    router = moe_block(model, layer).router

    def hook(module, inputs, output):
        logits = output[0].clone()
        logits[:, experts] = -float("inf")
        top_logits, top_index = logits.topk(module.top_k, dim=-1)
        weights = t.softmax(top_logits, dim=-1).type_as(output[1])
        return output[0], weights, top_index

    handle = router.register_forward_hook(hook)
    try:
        yield model
    finally:
        handle.remove()


if MAIN:
    tests.test_ablate_experts(ablate_experts, router_choices)

# %%

if MAIN:
    score_texts = TEXT_SETS["lesson: score"]  # not the texts `most_used` was chosen on
    base_loss = loss_by_domain(granite, granite_tokenizer, score_texts)
    print("intact loss (nats):", {d: round(v, 3) for d, v in base_loss.items()})

    def loss_change(layer, experts):
        with ablate_experts(granite, layer, experts):
            ablated = loss_by_domain(granite, granite_tokenizer, score_texts)
        return {d: ablated[d] - base_loss[d] for d in DOMAINS}

    random_experts = [e for e in t.randperm(GRANITE_EXPERTS, generator=t.Generator().manual_seed(0)).tolist()
                      if e != most_used][:3]
    ablations = {f"most used ({most_used})": loss_change(PROBE_LAYER, most_used)}
    for e in random_experts:
        ablations[f"random ({e})"] = loss_change(PROBE_LAYER, e)
    for name, change in ablations.items():
        print(f"{name:>18}:", {d: f"{v:+.4f}" for d, v in change.items()})

    fig, ax = plt.subplots(figsize=(8, 3))
    width = 0.2
    for k, (name, change) in enumerate(ablations.items()):
        ax.bar(np.arange(3) + (k - 1.5) * width, [change[d] for d in DOMAINS], width, label=name,
               color="#d1495b" if k == 0 else "#9aa5b1")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xticks=range(3), xticklabels=DOMAINS, ylabel="loss change (nats)",
           title="Removing one expert at layer 12 of Granite-MoE")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    my_sentence = "In 1969, 3 astronauts flew 384400 km to the moon."
    enc = granite_tokenizer(my_sentence, return_tensors="pt").to(real_device)
    picks = router_choices(granite, enc.input_ids, PROBE_LAYER)[0]
    top_digit_experts = set(enrichment.argsort(descending=True)[:4].tolist())
    for token_id, experts in zip(enc.input_ids[0].tolist(), picks.tolist()):
        marks = sum(e in top_digit_experts for e in experts)
        print(f"{granite_tokenizer.decode([token_id], clean_up_tokenization_spaces=False)!r:>12}  experts {sorted(experts)}  digit-enriched: {marks}")

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # CODE, PROSE or ARITHMETIC
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "a" to "e"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    quiz = Quiz({
        "Q1": Interval("c", points=2),
        "Q2": Interval("a", points=3),
        "Q3": Word("ARITHMETIC", points=2, choices=("CODE", "PROSE", "ARITHMETIC")),
        "Q4": Interval("b", points=4),
        "Q5": Interval("d", points=4),
    })
    quiz.score(my_answers)

# %%

from contextlib import ExitStack


def interval_letter(value: float, edges: Sequence[float]) -> str:
    """The interval a to e that `value` falls in; each interval includes its lower edge."""
    return "abcde"[sum(value >= edge for edge in edges)]


QUIZ_EDGES = {"Q1": (1.0, 1.4, 2.0, 2.8), "Q2": (0.6, 0.7, 0.8, 0.95), "Q4": (0.05, 0.22, 0.6, 1.2), "Q5": (0.3, 0.5, 0.7, 0.85)}
QUIZ_LAYER = 20


def no_expert_accuracy_by_operation(model: SparseMoETransformer, streams: MixedSequenceStreams) -> list[float]:
    """Accuracy on copy, successor and predecessor tokens with every expert removed, at unlimited capacity."""
    sequences = streams.final_test_sequences
    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    with t.inference_mode():
        logits = model(inputs, capacity_factor=math.inf, ablate_experts=(0, 1, 2), moe_token_mask=mask).logits
    right = logits.argmax(-1).eq(sequences[:, 1:]).float()
    return [float(right[inputs.eq(REGIME_TOKEN_OFFSET + operation)].mean()) for operation in range(3)]


def toy_quiz_runs(seeds: Sequence[int]) -> dict[str, list[float]]:
    """Q2 and Q5 for each seed, with the numbers their Reveals quote."""
    runs = defaultdict(list)
    for seed in seeds:
        model, streams = build_road_model(seed, routing="planted", road="open", capacity_factor=math.inf)
        train_stage(model, streams, seed, capacity_factor=math.inf, probe_every=180)
        _, *before = no_expert_accuracy_by_operation(model, streams)
        train_stage(model, streams, seed, start_step=180, capacity_factor=math.inf, offline_experts=(0,), probe_every=180)
        copied, *others = no_expert_accuracy_by_operation(model, streams)
        runs["Q2: successor and predecessor tokens sent to expert 0"].append(float(routing_by_regime(model, streams.final_test_sequences)[1:, 0].mean()))
        runs["Q2"].append(mean(others))
        runs["Q2: the same at step 180"].append(mean(before))
        runs["Q2: copy tokens"].append(copied)
        model, streams = train_road_condition(seed, routing="planted", road="closed", capacity_factor=0.5)
        accuracy, moe_output = evaluate_sparse(model, streams.final_test_sequences, capacity_factor=0.5)
        runs["Q5"].append(accuracy)
        runs["Q5 dropped"].append(moe_output.capacity.dropped_fraction)
    return runs


def granite_usage(texts: dict[str, list[str]]) -> t.Tensor:
    """How often each layer's router picks each expert on each kind of text, shape (kinds, layers, experts)."""
    counts = t.zeros(len(DOMAINS), GRANITE_LAYERS, GRANITE_EXPERTS, dtype=t.long)
    captured = {}
    handles = [  # router_choices for every layer in one forward pass
        moe_block(granite, layer).router.register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output[2])
        )
        for layer in range(GRANITE_LAYERS)
    ]
    try:
        for kind, enc in enumerate(encode_domains(granite_tokenizer, texts, real_device).values()):
            with t.inference_mode():
                granite(**enc)
            real_tokens = enc.attention_mask.bool().reshape(-1)
            for layer in range(GRANITE_LAYERS):
                picks = captured[layer][real_tokens]
                counts[kind, layer] = t.bincount(picks.flatten(), minlength=GRANITE_EXPERTS).cpu()
    finally:
        for handle in handles:
            handle.remove()
    return counts


def granite_quiz_runs(name: str, random_draws: int = 5) -> dict[str, dict[str, list[float]]]:
    """Q3 and Q4: experts chosen on one set of texts, loss changes measured on three others."""
    usage_counts = granite_usage(TEXT_SETS[f"{name}: choose"]).sum(0)
    top8 = usage_counts[QUIZ_LAYER].topk(GRANITE_TOP_K).indices.tolist()
    most_used_at = usage_counts.argmax(dim=1).tolist()
    generator = t.Generator().manual_seed(QUIZ_SETS.index(name))
    random_at = [  # the control for Q4: one random expert per layer, never that layer's most-used one
        [(most + int(t.randint(1, GRANITE_EXPERTS, (1,), generator=generator))) % GRANITE_EXPERTS for most in most_used_at]
        for _ in range(random_draws)
    ]
    score_sets = [TEXT_SETS[f"{name}: score {k}"] for k in (1, 2, 3)]
    intact = [loss_by_domain(granite, granite_tokenizer, texts) for texts in score_sets]

    def rises(cuts: dict[int, int | list[int]]) -> dict[str, list[float]]:
        """The rise in loss on each scoring set with `cuts` = {layer: experts} removed at the same time."""
        with ExitStack() as stack:
            for layer, experts in cuts.items():
                stack.enter_context(ablate_experts(granite, layer, experts))
            cut = [loss_by_domain(granite, granite_tokenizer, texts) for texts in score_sets]
        return {d.upper(): [after[d] - before[d] for after, before in zip(cut, intact)] for d in DOMAINS}

    draws = [rises(dict(enumerate(experts))) for experts in random_at]
    layer_usage = t.stack([granite_usage(texts)[:, QUIZ_LAYER] for texts in score_sets]).sum(0).float()
    return {
        "Q3": rises({QUIZ_LAYER: top8}),
        "Q3 share of slots": {d.upper(): [float(layer_usage[k, top8].sum() / layer_usage[k].sum())] for k, d in enumerate(DOMAINS)},
        "Q4": rises(dict(enumerate(most_used_at))),
        "Q4 random": {d.upper(): [mean(draw[d.upper()]) for draw in draws] for d in DOMAINS},  # one value per draw
    }


def mean(values):
    return sum(values) / len(values)


if MAIN:
    quiz_started = time.perf_counter()
    if real_device.type == "cuda":
        t.cuda.reset_peak_memory_stats()
    one_sided = load_balancing_loss(t.tensor([[0.5, 0.25, 0.25]]).repeat(12, 1), t.zeros(12, 1, dtype=t.long))
    key_runs = {"Q1": float(one_sided)}
    toy_sets = {"key": (101, 113, 127, 139, 151), "check 1": (211, 223, 227, 229, 233), "check 2": (307, 311, 313, 317, 331)}
    toy_runs = {name: toy_quiz_runs(seeds) for name, seeds in toy_sets.items()}
    granite_runs = {name: granite_quiz_runs(name) for name in QUIZ_SETS}
    print(f"Q1 load-balancing loss: {key_runs['Q1']:.4f}")
    for name in QUIZ_SETS:
        for question, values in toy_runs[name].items():
            print(f"{name:>8} {question}: {[round(v, 3) for v in values]}, mean {mean(values):.3f}")
        for question, by_kind in granite_runs[name].items():
            print(f"{name:>8} {question}:", {d: [round(v, 3) for v in vs] for d, vs in by_kind.items()})
    print(f"Quiz runs: {time.perf_counter() - quiz_started:.0f}s" + (
        f", peak GPU memory {t.cuda.max_memory_allocated() / 2**30:.1f} GB" if real_device.type == "cuda" else ""))

if MAIN:
    def measured_key(toy: dict, granite_part: dict) -> dict[str, str]:
        return {
            "Q1": interval_letter(key_runs["Q1"], QUIZ_EDGES["Q1"]),
            "Q2": interval_letter(mean(toy["Q2"]), QUIZ_EDGES["Q2"]),
            "Q3": max(granite_part["Q3"], key=lambda kind: mean(granite_part["Q3"][kind])),
            "Q4": interval_letter(mean(granite_part["Q4"]["PROSE"]), QUIZ_EDGES["Q4"]),
            "Q5": interval_letter(mean(toy["Q5"]), QUIZ_EDGES["Q5"]),
        }

    for name in toy_sets:
        key = measured_key(toy_runs[name], granite_runs[name])
        print(f"{name:>8} key:", key)
        for question, written in quiz.questions.items():
            points, _ = written.grade(key[question])
            assert points == written.out_of, f"{question} ({name} runs): the key says {written.key_text}, the runs say {key[question]}"
    print("The written key matches the key runs and both check runs.")

    quiz_figure = plot_quiz_runs(
        [
            {"title": "Q1: load-balancing loss", "ylabel": "loss", "values": {"computed": [key_runs["Q1"]]},
             "edges": QUIZ_EDGES["Q1"], "key": "c", "ylim": (0.5, 3.3)},
            {"title": "Q2: copy expert offline, then all removed", "ylabel": "accuracy on successor and predecessor",
             "values": {name: runs["Q2"] for name, runs in toy_runs.items()}, "edges": QUIZ_EDGES["Q2"], "key": "a",
             "ylim": (-0.05, 1.05)},
            {"title": "Q3: layer 20, 8 most-used removed", "ylabel": "rise in loss (nats)",
             "values": granite_runs["key"]["Q3"]},
            {"title": "Q4: most-used expert removed in every layer", "ylabel": "prose: rise in loss (nats)",
             "values": {name: runs["Q4"]["PROSE"] for name, runs in granite_runs.items()}, "edges": QUIZ_EDGES["Q4"],
             "key": quiz.questions["Q4"].key, "ylim": (0.02, 2.5), "log": True},
            {"title": "Q5: planted, closed road, capacity 0.5", "ylabel": "accuracy on final data",
             "values": {name: runs["Q5"] for name, runs in toy_runs.items()}, "edges": QUIZ_EDGES["Q5"], "key": "d",
             "ylim": (0.1, 1.0)},
        ],
        root_dir / chapter / "exercises" / section / "media" / "quiz_runs.png",
    )
    plt.show()

# %%

class CachedMoETransformerBlock(MoETransformerBlock):
    """Your block, with the attention cache going in and coming out."""

    def forward(
        self,
        hidden: t.Tensor,
        *,
        past_kv: tuple[t.Tensor, t.Tensor] | None = None,
        token_mask: t.Tensor | None = None,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
    ) -> tuple[t.Tensor, tuple[t.Tensor, t.Tensor], MoEForwardOutput]:
        attention_output, cache = self.attention(self.attention_norm(hidden), past_kv)
        hidden = hidden + attention_output
        moe_output = self.moe(
            self.moe_norm(hidden),
            token_mask=token_mask,
            capacity_factor=capacity_factor,
            ablate_experts=ablate_experts,
        )
        return hidden + moe_output.output, cache, moe_output


class CachedMoETransformer(SparseMoETransformer):
    """Your model with a key-value cache, and greedy generation on top of it."""

    def __init__(self, config: MoEConfig):
        super().__init__(config)
        use_block_class(self, CachedMoETransformerBlock)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        caches: Sequence[tuple[t.Tensor, t.Tensor] | None] | None = None,
        use_cache: bool = False,
        capacity_factor: float | None = None,
        ablate_experts: Iterable[int] = (),
        moe_token_mask: t.Tensor | None = None,
    ) -> ModelOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence).")
        batch, sequence = input_ids.shape
        if sequence == 0:
            raise ValueError("input_ids must contain at least one token.")
        if caches is None:
            caches = [None] * len(self.blocks)
        if len(caches) != len(self.blocks):
            raise ValueError("One cache entry is required per transformer block.")
        if any(cache is None for cache in caches) and not all(cache is None for cache in caches):
            raise ValueError("Caches must be either empty for every layer or populated for every layer.")
        past_lengths: list[int] = []
        for cache in caches:
            if cache is None:
                past_lengths.append(0)
                continue
            if not isinstance(cache, (tuple, list)) or len(cache) != 2:
                raise ValueError("Each layer cache must be a (key, value) pair.")
            key, value = cache
            expected_prefix = (batch, self.config.n_heads)
            if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
                raise ValueError("Cached keys and values must share shape (batch, heads, time, head_dim).")
            if key.shape[:2] != expected_prefix or key.shape[-1] != self.config.d_model // self.config.n_heads:
                raise ValueError("Cache batch, head, or head-dimension does not match the model input.")
            if key.device != input_ids.device or value.device != input_ids.device:
                raise ValueError("Caches and input_ids must be on the same device.")
            past_lengths.append(key.shape[-2])
        if len(set(past_lengths)) != 1:
            raise ValueError("Every layer cache must contain the same number of past tokens.")
        past_length = past_lengths[0]
        positions = past_length + t.arange(sequence, device=input_ids.device)
        if int(positions[-1]) >= self.config.max_seq_len:
            raise ValueError("Sequence exceeds max_seq_len.")
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)[None]
        new_caches, moe_outputs = [], []
        token_mask = (
            t.ones((batch, sequence), dtype=t.bool, device=input_ids.device)
            if moe_token_mask is None
            else moe_token_mask.to(device=input_ids.device, dtype=t.bool)
        )
        if token_mask.shape != input_ids.shape:
            raise ValueError("moe_token_mask must have the same shape as input_ids.")
        for block, cache in zip(self.blocks, caches, strict=True):
            hidden, new_cache, moe_output = block(
                hidden,
                past_kv=cache,
                token_mask=token_mask,
                capacity_factor=capacity_factor,
                ablate_experts=ablate_experts,
            )
            new_caches.append(new_cache)
            moe_outputs.append(moe_output)
        logits = self.lm_head(self.final_norm(hidden))
        return ModelOutput(logits, tuple(moe_outputs), tuple(new_caches) if use_cache else None)

    @t.inference_mode()
    def greedy_generate(self, input_ids: t.Tensor, max_new_tokens: int) -> t.Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative.")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape (batch, nonzero sequence).")
        if input_ids.shape[1] + max_new_tokens > self.config.max_seq_len:
            raise ValueError("Requested generation exceeds max_seq_len.")
        generated = input_ids
        caches = None
        next_input = input_ids
        for _ in range(max_new_tokens):
            output = self(next_input, caches=caches, use_cache=True, capacity_factor=math.inf)
            next_input = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = t.cat([generated, next_input], dim=1)
            caches = output.caches
        return generated

if MAIN:
    tests.test_cached_and_full_passes_agree(CachedMoETransformer)
    tests.test_finite_capacity_resets_per_chunk_and_unbounded_greedy_is_exact(CachedMoETransformer)
    tests.test_malformed_caches_are_rejected(CachedMoETransformer)

# %%

@contextmanager
def force_expert(model: SparseMoETransformer, expert: int):
    """Inside the block, every router sends every token to `expert`."""

    if not 0 <= expert < model.config.n_experts:
        raise ValueError("expert is outside the expert range.")

    def hook(module, inputs, logits):
        forced = t.full_like(logits, -30.0)
        forced[:, expert] = 30.0
        return forced

    handles = [block.moe.router.register_forward_hook(hook) for block in model.blocks]
    try:
        yield model
    finally:
        for handle in handles:
            handle.remove()

if MAIN:
    tests.test_force_expert_sends_every_token_there_and_undoes_itself(force_expert)

if MAIN:
    for seed in (7, 19, 31):
        forced_model, forced_streams = train_road_condition(seed, routing="planted", road="closed", capacity_factor=math.inf)
        forced_inputs, forced_targets = forced_streams.final_test_sequences[:, :-1], forced_streams.final_test_sequences[:, 1:]
        forced_mask = forced_inputs.ge(REGIME_TOKEN_OFFSET) & forced_inputs.lt(DATA_TOKEN_OFFSET)
        own_routes = routing_by_regime(forced_model, forced_streams.final_test_sequences)
        print(f"seed {seed}: accuracy on copy, successor, predecessor tokens when all of them go to one expert")
        for expert in range(3):
            with force_expert(forced_model, expert), t.inference_mode():
                guesses = forced_model(forced_inputs, capacity_factor=math.inf, moe_token_mask=forced_mask).logits.argmax(-1)
            right = guesses.eq(forced_targets).float()
            accuracies = [round(float(right[forced_inputs.eq(REGIME_TOKEN_OFFSET + k)].mean()), 2) for k in range(3)]
            print(f"  expert {expert}: {accuracies}, and its normal share of those tokens {[round(float(v), 2) for v in own_routes[:, expert]]}")

# %%

def permute_moe_experts(moe: SparseMoE, permutation: Sequence[int]) -> SparseMoE:
    """Relabel router outputs and experts together, preserving the represented function."""

    permutation = tuple(permutation)
    if sorted(permutation) != list(range(moe.config.n_experts)):
        raise ValueError("permutation must contain every expert exactly once.")
    result = copy.deepcopy(moe)
    with t.no_grad():
        result.router.weight.copy_(moe.router.weight[list(permutation)])
        result.router.bias.copy_(moe.router.bias[list(permutation)])
    result.expert_mlps.experts = nn.ModuleList(
        [copy.deepcopy(moe.expert_mlps.experts[index]) for index in permutation]
    )
    return result

if MAIN:
    tests.test_coherent_expert_permutation_is_invariant(permute_moe_experts)

# %%

def paired_factorial_effects(condition_values: dict[str, float]) -> dict[str, float]:
    """Signed within-initialization effects for the 2x2 aux/z design.

    Main effects are ``mean(with factor) - mean(without factor)``. The
    interaction is the aux effect with z minus the aux effect without z.
    """

    required = {"aux+z", "aux-only", "z-only", "neither"}
    if set(condition_values) != required:
        raise ValueError(f"condition_values must have exactly {sorted(required)}.")
    aux_z = float(condition_values["aux+z"])
    aux_only = float(condition_values["aux-only"])
    z_only = float(condition_values["z-only"])
    neither = float(condition_values["neither"])
    return {
        "aux_main_effect": 0.5 * ((aux_z - z_only) + (aux_only - neither)),
        "z_main_effect": 0.5 * ((aux_z - aux_only) + (z_only - neither)),
        "aux_z_interaction": (aux_z - z_only) - (aux_only - neither),
    }

if MAIN:
    tests.test_paired_factorial_effects_are_signed_with_minus_without(paired_factorial_effects)

if MAIN:
    for outcome in ("load_entropy", "dropped_fraction", "log_partition_rms"):
        effects = []
        for seed in (7, 19, 31):
            values = {row["condition"]: row[outcome] for row in factorial["rows"] if row["seed"] == seed and outcome in row}
            effects.append(paired_factorial_effects(values))
        print(f"paired effects on {outcome:>17s}: aux {[round(e['aux_main_effect'], 3) for e in effects]}, "
              f"z {[round(e['z_main_effect'], 3) for e in effects]}")

# %%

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

if MAIN:
    tests.test_measured_ffn_accounting_matches_slots_and_keeps_router_overhead_separate(measured_compute_accounting)

if MAIN:
    work_model, work_streams = build_road_model(7, routing="learned", road="open")  # the count doesn't depend on training
    work_inputs = work_streams.final_test_sequences[:, :-1]
    work_mask = work_inputs.ge(REGIME_TOKEN_OFFSET) & work_inputs.lt(DATA_TOKEN_OFFSET)
    work_output = work_model(work_inputs, capacity_factor=1.0, moe_token_mask=work_mask).moe_outputs[0]
    work = measured_compute_accounting(work_model, work_output, work_mask)
    print(f"executed FFN slots, sparse vs dense: {work['sparse_executed_ffn_slots']:.0f} vs {work['dense_executed_ffn_slots']:.0f}; "
          f"router positions {work['router_evaluated_positions']:.0f}")

# %%

@t.inference_mode()
def delexicalized_router_event_features(
    model: SparseMoETransformer,
    sequences: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Return router features after hiding the current operation token.

    Each operation event becomes one evaluation row. Its exact causal prefix is
    retained, but the current operation token is replaced by ``BOS_TOKEN``.
    Future tokens cannot affect the selected router state because attention is
    causal. The resulting probe therefore measures context-only decodability,
    not the trivial identity of the token presented to the router.
    """

    inputs = sequences[:, :-1]
    operation_mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    row_ids, positions = t.nonzero(operation_mask, as_tuple=True)
    if row_ids.numel() == 0:
        raise ValueError("sequences must contain at least one operation event.")
    event_inputs = inputs[row_ids].clone()
    event_masks = operation_mask[row_ids]
    event_ids = t.arange(row_ids.numel(), device=inputs.device)
    labels = event_inputs[event_ids, positions] - REGIME_TOKEN_OFFSET
    event_inputs[event_ids, positions] = BOS_TOKEN
    route = model(
        event_inputs,
        capacity_factor=math.inf,
        moe_token_mask=event_masks,
    ).moe_outputs[-1].router
    return route.probabilities[event_ids, positions], labels


def fit_router_probe(features: t.Tensor, labels: t.Tensor, n_classes: int = 3, ridge: float = 1e-3) -> t.Tensor:
    """Closed-form ridge probe with an explicit bias column."""

    design = t.cat([features, t.ones(features.shape[0], 1, device=features.device)], dim=1)
    targets = F.one_hot(labels, num_classes=n_classes).float()
    identity = t.eye(design.shape[1], device=design.device, dtype=design.dtype)
    return t.linalg.solve(design.T @ design + ridge * identity, design.T @ targets)


def predict_router_probe(features: t.Tensor, weights: t.Tensor) -> t.Tensor:
    design = t.cat([features, t.ones(features.shape[0], 1, device=features.device)], dim=1)
    return (design @ weights).argmax(dim=-1)

if MAIN:
    tests.test_router_probe_recovers_known_histograms(fit_router_probe, predict_router_probe)
if MAIN:
    tests.test_delexicalized_router_probe_hides_current_operation_token(delexicalized_router_event_features)

if MAIN:
    delex_demo_operations = t.tensor([
        [0, 1, 2, 0],
        [1, 1, 2, 0],
        [2, 1, 2, 0],
    ])
if MAIN:
    delex_demo_sequences = make_regime_sequences(
        delex_demo_operations,
        t.tensor([2, 2, 2]),
        n_data_tokens=5,
    )
if MAIN:
    delex_demo_model = SparseMoETransformer(
        MoEConfig(d_model=12, n_heads=3, d_expert=18, max_seq_len=20)
    ).eval()
if MAIN:
    delex_demo_features, delex_demo_labels = delexicalized_router_event_features(
        delex_demo_model,
        delex_demo_sequences,
    )
if MAIN:
    delex_first_events = t.arange(3) * delex_demo_operations.shape[1]
if MAIN:
    print("first-event labels:", delex_demo_labels[delex_first_events].tolist())
if MAIN:
    print("matched-prefix delexicalized features:\n", delex_demo_features[delex_first_events])

# %%

def router_event_features(model: SparseMoETransformer, sequences: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """The same features as yours, but the router gets to see the operation token."""

    inputs = sequences[:, :-1]
    mask = inputs.ge(REGIME_TOKEN_OFFSET) & inputs.lt(DATA_TOKEN_OFFSET)
    with t.inference_mode():
        router = model(inputs, capacity_factor=math.inf, moe_token_mask=mask).moe_outputs[-1].router
    return router.probabilities[mask], inputs[mask] - REGIME_TOKEN_OFFSET


def probe_accuracies(model: SparseMoETransformer, streams: MixedSequenceStreams, seed: int) -> dict[str, float]:
    """Accuracy on final data of probes fitted on dev data; 'shuffled' is the mean over 16 shuffles of the dev labels."""

    accuracies = {}
    for name, get_features in (("visible", router_event_features), ("hidden", delexicalized_router_event_features)):
        dev_features, dev_labels = get_features(model, streams.dev_sequences)
        final_features, final_labels = get_features(model, streams.final_test_sequences)

        def accuracy(labels):
            guesses = predict_router_probe(final_features, fit_router_probe(dev_features, labels))
            return float(guesses.eq(final_labels).float().mean())

        accuracies[name] = accuracy(dev_labels)
    generator = t.Generator().manual_seed(seed)
    shuffles = [dev_labels[t.randperm(dev_labels.numel(), generator=generator)] for _ in range(16)]
    accuracies["hidden, shuffled labels"] = float(np.mean([accuracy(labels) for labels in shuffles]))
    return accuracies


if MAIN:
    for seed, balanced_model, balanced_streams in factorial["balanced"]:
        scores = probe_accuracies(balanced_model, balanced_streams, seed)
        print(f"seed {seed}, operation token " + ", ".join(f"{name}: {value:.3f}" for name, value in scores.items()))
    print(f"best possible guess from the operations so far: {prefix_only_operation_accuracy(9):.3f}")

# %%
