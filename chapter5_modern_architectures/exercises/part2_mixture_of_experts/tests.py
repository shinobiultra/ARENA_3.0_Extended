from __future__ import annotations

import copy
import math
from collections.abc import Callable

import pytest
import torch as t
import torch.nn.functional as F


def _solutions():
    from . import solutions

    return solutions


def test_topk_router_exact(topk_router: Callable | None = None):
    solutions = _solutions()
    topk_router = topk_router or solutions.topk_router
    logits = t.log(t.tensor([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]], dtype=t.float64))
    result = topk_router(logits, 2)
    t.testing.assert_close(result.probabilities, logits.exp(), rtol=1e-12, atol=1e-12)
    assert result.topk_indices.tolist() == [[0, 1], [2, 0]], (
        "Top-k must rank experts independently for each token. A common bug is sorting the token axis."
    )
    t.testing.assert_close(result.topk_gates.sum(dim=-1), t.ones(2, dtype=t.float64))
    t.testing.assert_close(result.topk_gates[0], t.tensor([2 / 3, 1 / 3], dtype=t.float64))
    t.testing.assert_close(result.topk_affinities[0], t.tensor([0.6, 0.3], dtype=t.float64))
    print("All tests in `test_topk_router_exact` passed!")


def test_topk_router_ties_are_portable_and_switch_top1_has_task_gradient(
    topk_router: Callable | None = None,
):
    solutions = _solutions()
    topk_router = topk_router or solutions.topk_router
    tied_logits = t.tensor([[2.0, 2.0, 2.0], [1.0, 3.0, 3.0]])
    route = topk_router(tied_logits, 2)
    assert route.topk_indices.tolist() == [[0, 1], [1, 2]], (
        "Equal affinities must use lower expert index as the explicit portable tie-break."
    )
    # Wide ties: `torch.topk` promises no order among equal values, and here it doesn't start from the lowest index.
    wide = topk_router(t.tensor([[2.0] * 8, [1.0] + [5.0] * 6 + [0.0]]), 3)
    four = topk_router(t.zeros(1, 4), 2)
    assert wide.topk_indices.tolist() == [[0, 1, 2], [1, 2, 3]] and four.topk_indices.tolist() == [[0, 1]], (
        "If logits are equal, the lower expert index wins, also when many experts tie. torch.topk doesn't promise that."
    )

    logits = t.tensor([[0.3, -0.2, 0.1]], requires_grad=True)
    top1 = topk_router(logits, 1)
    expected_gate = logits.softmax(dim=-1).max(dim=-1, keepdim=True).values
    t.testing.assert_close(top1.topk_gates, expected_gate)
    assert not bool(top1.topk_gates.eq(1).all()), (
        "Switch top-1 scales the selected expert by its full-softmax probability; "
        "it is not a normalized-to-one straight-through gate."
    )
    expert_values = t.tensor([[2.0, -1.0, 0.5]])
    selected_values = expert_values.gather(1, top1.topk_indices)
    loss = (top1.topk_gates * selected_values).sum()
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0, (
        "The selected Switch probability must preserve an ordinary task-loss router gradient."
    )
    print("All tests in `test_topk_router_ties_are_portable_and_switch_top1_has_task_gradient` passed!")


def test_capacity_ledger_exact(compute_capacity_state: Callable | None = None):
    solutions = _solutions()
    compute_capacity_state = compute_capacity_state or solutions.compute_capacity_state
    indices = t.tensor([[0, 1], [0, 2], [0, 1], [2, 1]])
    gates = t.tensor([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    ledger = compute_capacity_state(indices, gates, n_experts=3, capacity_factor=0.75)
    assert ledger.capacity == 2, "capacity = ceil(factor * tokens * top_k / experts) = ceil(2)."
    assert ledger.requested_counts.tolist() == [3, 3, 2], "requested_counts: how many assignments chose each expert."
    assert ledger.kept_counts.tolist() == [2, 2, 2], "kept_counts: how many of them got a slot (at most 2 each here)."
    assert ledger.dropped_count == 2, "dropped_count = requested - kept = 8 - 6."
    assert ledger.slot_indices.tolist() == [[0, 0], [1, 0], [-1, 1], [1, -1]], (
        "Causal overflow must retain eligible assignments left-to-right and mark drops with slot -1."
    )
    print("All tests in `test_capacity_ledger_exact` passed!")


def test_capacity_is_left_to_right_and_handles_partial_masked_and_empty_batches(
    compute_capacity_state: Callable | None = None,
):
    solutions = _solutions()
    compute_capacity_state = compute_capacity_state or solutions.compute_capacity_state
    indices = t.tensor([[0], [0], [0], [1], [1], [2]])
    affinities = t.tensor([[0.10], [0.95], [0.60], [0.40], [0.30], [0.20]])
    ledger = compute_capacity_state(indices, affinities, 3, capacity_factor=1.0)
    assert ledger.capacity == 2, "capacity = ceil(1.0 * 6 tokens / 3 experts)."
    assert ledger.requested_counts.tolist() == [3, 2, 1], "requested_counts: how many assignments chose each expert."
    assert ledger.kept_counts.tolist() == [2, 2, 1], "Expert 0 has room for 2 of its 3 tokens."
    assert ledger.keep_mask[:, 0].tolist() == [True, True, False, True, True, True], (
        "Future high-affinity tokens must not displace earlier decoder assignments."
    )
    reversed_affinity = compute_capacity_state(indices, affinities.flip(0), 3, capacity_factor=1.0)
    assert t.equal(reversed_affinity.keep_mask, ledger.keep_mask), "Affinities must not decide who gets a slot."

    mask = t.tensor([True, False, True, True, False, True])
    masked = compute_capacity_state(indices, affinities, 3, capacity_factor=1.0, token_mask=mask)
    assert masked.capacity == 2, "Only the 4 active tokens count towards the quota: ceil(1.0 * 4 / 3) = 2."
    assert masked.requested_counts.tolist() == [2, 1, 1], "Masked tokens request nothing."
    assert masked.kept_counts.tolist() == [2, 1, 1], "Every active token fits here."
    assert not bool(masked.keep_mask[~mask].any()), "A masked token never gets a slot."

    empty = compute_capacity_state(
        indices,
        affinities,
        3,
        capacity_factor=1.0,
        token_mask=t.zeros(6, dtype=t.bool),
    )
    assert empty.capacity == 0, "With no active tokens, no slots are needed."
    assert empty.requested_counts.tolist() == [0, 0, 0], "Masked tokens request nothing."
    assert empty.dropped_count == 0 and empty.dropped_fraction == 0.0, "Nothing requested means nothing dropped: 0.0, not NaN."
    assert empty.slot_indices.eq(-1).all(), "Masked tokens get slot -1."
    print("All tests in `test_capacity_is_left_to_right_and_handles_partial_masked_and_empty_batches` passed!")


def test_capacity_is_prefix_and_batch_invariant(
    compute_capacity_state: Callable | None = None,
):
    solutions = _solutions()
    compute_capacity_state = compute_capacity_state or solutions.compute_capacity_state
    prefix = t.tensor([[0], [0], [1]])
    first = t.cat([prefix, t.tensor([[2], [2], [2]])])
    second = t.cat([prefix, t.tensor([[0], [1], [0]])])
    affinities = t.linspace(0.1, 0.9, 6)[:, None]
    first_ledger = compute_capacity_state(first, affinities, 3, 1.0)
    second_ledger = compute_capacity_state(second, affinities.flip(0), 3, 1.0)
    later = "The two sequences start alike, so their first three tokens must be treated alike, whatever comes later."
    assert t.equal(first_ledger.keep_mask[:3], second_ledger.keep_mask[:3]), later
    assert t.equal(first_ledger.slot_indices[:3], second_ledger.slot_indices[:3]), later

    batched_indices = t.stack([first, second])
    batched_affinities = t.stack([affinities, affinities.flip(0)])
    batched = compute_capacity_state(batched_indices, batched_affinities, 3, 1.0)
    alone = "Every row has its own slots: a row in a batch gets what it would get alone."
    assert t.equal(batched.keep_mask[0], first_ledger.keep_mask), alone
    assert t.equal(batched.slot_indices[0], first_ledger.slot_indices), alone
    assert t.equal(batched.keep_mask[1], second_ledger.keep_mask), alone
    assert t.equal(batched.slot_indices[1], second_ledger.slot_indices), alone
    # Six active tokens in row 0 and three in row 1, all for expert 0: quotas of 2 and 1.
    uneven = compute_capacity_state(
        t.zeros(2, 6, 1, dtype=t.long), t.ones(2, 6, 1), 3, 1.0,
        token_mask=t.tensor([[True] * 6, [True] * 3 + [False] * 3]),
    )
    assert uneven.keep_mask[..., 0].sum(1).tolist() == [2, 1], (
        "Each row's quota comes from its own active tokens: ceil(6 / 3) = 2 and ceil(3 / 3) = 1, not the largest for all."
    )
    assert uneven.capacity == 2, "capacity is the largest quota over the rows."
    assert uneven.dropped_count == 6 and uneven.dropped_fraction == pytest.approx(6 / 9), (
        "9 tokens asked for a slot and 6 were dropped: dropped_fraction is 6 / 9. Padding asks for nothing, so don't count it."
    )
    print("All tests in `test_capacity_is_prefix_and_batch_invariant` passed!")


def test_dispatch_and_combine_manual(
    dispatch_tokens: Callable | None = None,
    combine_expert_outputs: Callable | None = None,
):
    solutions = _solutions()
    dispatch_tokens = dispatch_tokens or solutions.dispatch_tokens
    combine_expert_outputs = combine_expert_outputs or solutions.combine_expert_outputs
    tokens = t.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    indices = t.tensor([[0, 1], [1, 0], [0, 1]])
    gates = t.tensor([[0.75, 0.25], [0.6, 0.4], [0.55, 0.45]])
    ledger = solutions.compute_capacity_state(indices, gates, 2, capacity_factor=1.0)
    dispatched = dispatch_tokens(tokens, indices, ledger, 2)
    assert dispatched.shape == (2, 3, 2)
    expert_outputs = t.stack([dispatched[0] * 2, dispatched[1] * -1])
    combined, weight = combine_expert_outputs(expert_outputs, indices, gates, ledger)
    expected = t.tensor([[1.25, 12.5], [0.4, 4.0], [1.95, 19.5]])
    t.testing.assert_close(combined, expected)
    t.testing.assert_close(weight, t.ones(3))

    # Token 1 asks for experts 0 and 2, but token 0 has already filled expert 0's only slot.
    indices = t.tensor([[0, 1], [0, 2]])
    gates = t.tensor([[0.5, 0.5], [0.8, 0.2]])
    ledger = solutions.compute_capacity_state(indices, gates, 3, capacity_factor=0.5)
    assert ledger.keep_mask.tolist() == [[True, True], [False, True]]
    combined, weight = combine_expert_outputs(t.full((3, 1, 1), 10.0), indices, gates, ledger)
    t.testing.assert_close(combined, t.tensor([[10.0], [2.0]]), msg=(
        "A token that keeps only its 0.2-gate route gets 0.2 * expert output: don't renormalize the surviving gates."
    ))
    t.testing.assert_close(weight, t.tensor([1.0, 0.2]), msg="combined_weight is the sum of the gates that survived.")
    print("All tests in `test_dispatch_and_combine_manual` passed!")


def test_dispatch_and_combine_preserve_activation_and_gate_gradients(
    dispatch_tokens: Callable | None = None,
    combine_expert_outputs: Callable | None = None,
):
    solutions = _solutions()
    dispatch_tokens = dispatch_tokens or solutions.dispatch_tokens
    combine_expert_outputs = combine_expert_outputs or solutions.combine_expert_outputs
    tokens = t.randn(4, 3, requires_grad=True)
    indices = t.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    affinities = t.tensor([[0.9, 0.2], [0.8, 0.4], [0.7, 0.6], [0.5, 0.3]])
    gates = t.tensor([[0.7, 0.3], [0.6, 0.4], [0.55, 0.45], [0.8, 0.2]], requires_grad=True)
    ledger = solutions.compute_capacity_state(indices, affinities, 2, capacity_factor=1.0)
    dispatched = dispatch_tokens(tokens, indices, ledger, 2)
    expert_outputs = dispatched.square()
    combined, _ = combine_expert_outputs(expert_outputs, indices, gates, ledger)
    combined.sum().backward()
    assert tokens.grad is not None and float(tokens.grad.abs().sum()) > 0
    assert gates.grad is not None and float(gates.grad.abs().sum()) > 0
    print("All tests in `test_dispatch_and_combine_preserve_activation_and_gate_gradients` passed!")


def test_expert_mlps_are_independent_and_differentiable(ExpertMLPs: type | None = None):
    solutions = _solutions()
    ExpertMLPs = ExpertMLPs or solutions.ExpertMLPs
    t.manual_seed(0)
    experts = ExpertMLPs(3, 4, 7)
    inputs = t.randn(3, 5, 4, requires_grad=True)
    outputs = experts(inputs)
    assert outputs.shape == inputs.shape
    for index in range(3):
        t.testing.assert_close(outputs[index], experts.experts[index](inputs[index]), msg=(
            f"Buffer {index} must go through expert {index}'s own MLP."
        ))
    batched_inputs = t.randn(2, 3, 5, 4)
    batched = experts(batched_inputs)
    for index in range(3):
        t.testing.assert_close(batched[:, index], experts.experts[index](batched_inputs[:, index]), msg=(
            f"With a batch dimension, buffer {index} must still go through expert {index}'s own MLP."
        ))
    outputs.square().sum().backward()
    assert inputs.grad is not None and float(inputs.grad.abs().sum()) > 0
    assert experts.experts[0][0].weight.data_ptr() != experts.experts[1][0].weight.data_ptr(), (
        "Experts must own independent parameters rather than sharing one MLP instance."
    )
    print("All tests in `test_expert_mlps_are_independent_and_differentiable` passed!")


def test_router_losses_have_semantic_controls(
    load_balancing_loss: Callable | None = None,
    router_z_loss: Callable | None = None,
):
    solutions = _solutions()
    load_balancing_loss = load_balancing_loss or solutions.load_balancing_loss
    router_z_loss = router_z_loss or solutions.router_z_loss
    balanced_probabilities = t.full((6, 3), 1 / 3)
    balanced_indices = t.tensor([[0], [1], [2], [0], [1], [2]])
    collapsed_probabilities = t.tensor([[0.98, 0.01, 0.01]]).repeat(6, 1)
    collapsed_indices = t.zeros(6, 1, dtype=t.long)
    balanced = load_balancing_loss(balanced_probabilities, balanced_indices)
    collapsed = load_balancing_loss(collapsed_probabilities, collapsed_indices)
    assert float(balanced) == pytest.approx(1.0, abs=1e-6)
    assert float(collapsed) > float(balanced) + 1.8
    # Soft importance [0.3, 0.45, 0.25] and hard load [0.5, 0.5, 0] differ: 3 * (0.3 * 0.5 + 0.45 * 0.5) = 1.125.
    uneven = load_balancing_loss(t.tensor([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]]), t.tensor([[0], [1]]))
    assert float(uneven) == pytest.approx(1.125, abs=1e-6), (
        "The aux loss multiplies the mean probability by the fraction of hard choices: use both factors."
    )
    # Top-2: load is the share of all four choices, [0.5, 0.25, 0.25], so the loss is 3 * (0.5 * 0.5 + 0.3 * 0.25 + 0.2 * 0.25).
    top2 = load_balancing_loss(t.tensor([[0.6, 0.3, 0.1], [0.4, 0.3, 0.3]]), t.tensor([[0, 1], [0, 2]]))
    assert float(top2) == pytest.approx(1.125, abs=1e-6), (
        "With top-2 every token makes two choices, and load is an expert's share of all of them: the loads add up to 1, not to 2."
    )
    # Padding rows must not count: the masked loss equals the loss on the kept rows alone.
    logits, choices = t.tensor([[2.0, 0.0, 1.0], [9.0, 0.0, 0.0], [0.0, 1.0, 3.0]]), t.tensor([[0], [0], [2]])
    keep = t.tensor([True, False, True])
    t.testing.assert_close(
        load_balancing_loss(logits.softmax(-1), choices, keep), load_balancing_loss(logits[keep].softmax(-1), choices[keep]),
        msg="load_balancing_loss must average only over the tokens where token_mask is True.",
    )
    t.testing.assert_close(router_z_loss(logits, keep), router_z_loss(logits[keep]), msg=(
        "router_z_loss must average only over the tokens where token_mask is True."
    ))
    collapsed_logits = t.tensor([[4.0, -2.0, -2.0]]).repeat(6, 1).requires_grad_()
    collapsed_loss = load_balancing_loss(
        collapsed_logits.softmax(dim=-1),
        collapsed_indices,
    )
    collapsed_loss.backward()
    assert bool((collapsed_logits.grad[:, 0] > 0).all())
    assert bool((collapsed_logits.grad[:, 1:] < 0).all()), (
        "Gradient descent on the aux loss must lower the overloaded expert and raise unused experts."
    )

    two_tokens = t.tensor([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]])  # log-partitions log(3) and 3 + log(3)
    assert float(router_z_loss(two_tokens)) == pytest.approx((math.log(3) ** 2 + (3 + math.log(3)) ** 2) / 2, rel=1e-5), (
        "z-loss is the mean over tokens of the squared log-partition: square first, then average."
    )
    logits = t.tensor([[1.0, -1.0, 0.0]])
    shifted = logits + 10
    assert float(router_z_loss(shifted)) > float(router_z_loss(logits)) + 50, (
        "z-loss must notice a common logit shift even though softmax routing does not."
    )
    common_logits = t.full((4, 3), 6.0, requires_grad=True)
    before_probabilities = common_logits.softmax(dim=-1).detach()
    before_scale = solutions.router_log_partition_rms(common_logits.detach())
    router_z_loss(common_logits).backward()
    updated_logits = common_logits.detach() - 0.1 * common_logits.grad
    after_scale = solutions.router_log_partition_rms(updated_logits)
    assert after_scale < before_scale
    t.testing.assert_close(updated_logits.softmax(dim=-1), before_probabilities)
    assert before_scale**2 == pytest.approx(float(router_z_loss(common_logits.detach())), rel=1e-6)
    print("All tests in `test_router_losses_have_semantic_controls` passed!")


def test_paired_factorial_effects_are_signed_with_minus_without(
    paired_factorial_effects: Callable | None = None,
):
    solutions = _solutions()
    paired_factorial_effects = paired_factorial_effects or solutions.paired_factorial_effects
    effects = paired_factorial_effects(
        {"aux+z": 13.0, "aux-only": 9.0, "z-only": 7.0, "neither": 5.0}
    )
    assert effects == {
        "aux_main_effect": 5.0,
        "z_main_effect": 3.0,
        "aux_z_interaction": 2.0,
    }
    with pytest.raises(ValueError):
        paired_factorial_effects({"aux+z": 1.0})
    print("All tests in `test_paired_factorial_effects_are_signed_with_minus_without` passed!")


def test_sparse_moe_matches_unbounded_bruteforce(SparseMoE: type | None = None):
    solutions = _solutions()
    SparseMoE = SparseMoE or solutions.SparseMoE
    t.manual_seed(1)
    config = solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=12, top_k=2)
    moe = SparseMoE(config).eval()
    hidden = t.randn(2, 4, 8)
    actual = moe(hidden, capacity_factor=float("inf"))
    flat = hidden.reshape(-1, 8)
    logits = moe.router(flat)
    route = solutions.topk_router(logits, 2)
    expected = t.zeros_like(flat)
    for token in range(flat.shape[0]):
        for rank in range(2):
            expert = int(route.topk_indices[token, rank])
            expected[token] += route.topk_gates[token, rank] * moe.expert_mlps.experts[expert](flat[token])
    t.testing.assert_close(actual.output, expected.reshape_as(hidden), rtol=1e-5, atol=1e-6)
    assert actual.capacity.dropped_count == 0
    print("All tests in `test_sparse_moe_matches_unbounded_bruteforce` passed!")


def test_ablating_an_expert_removes_only_that_experts_tokens(SparseMoE: type | None = None):
    solutions = _solutions()
    SparseMoE = SparseMoE or solutions.SparseMoE
    t.manual_seed(3)
    config = solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=12, top_k=1, router_bias_init=0.0)
    moe = SparseMoE(config).eval()
    hidden = t.randn(5, 6, 8)  # more sequences than experts: a batch-axis slip would show here
    intact = moe(hidden, capacity_factor=float("inf"))
    routed = intact.router.topk_indices[..., 0]
    for expert in range(3):
        ablated = moe(hidden, capacity_factor=float("inf"), ablate_experts=(expert,))
        on_expert = routed.eq(expert)
        assert bool(on_expert.any()), "The fixture should send at least one token to every expert."
        t.testing.assert_close(ablated.output[on_expert], t.zeros_like(ablated.output[on_expert]))
        t.testing.assert_close(ablated.output[~on_expert], intact.output[~on_expert])
    print("All tests in `test_ablating_an_expert_removes_only_that_experts_tokens` passed!")


def test_top1_sparse_moe_language_path_reaches_router(SparseMoE: type | None = None):
    solutions = _solutions()
    SparseMoE = SparseMoE or solutions.SparseMoE
    t.manual_seed(13)
    config = solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=12, top_k=1)
    moe = SparseMoE(config)
    hidden = t.randn(2, 4, 8)
    output = moe(hidden, capacity_factor=math.inf)
    output.output.square().mean().backward()
    gradient = moe.router.weight.grad
    assert gradient is not None and float(gradient.abs().sum()) > 0, (
        "With aux and z coefficients set to zero, top-1 task loss must still train the router through the selected full-softmax probability."
    )
    print("All tests in `test_top1_sparse_moe_language_path_reaches_router` passed!")


def test_capacity_drop_accounting_is_visible(SparseMoE: type | None = None):
    solutions = _solutions()
    SparseMoE = SparseMoE or solutions.SparseMoE
    config = solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=12, router_bias_init=20)
    moe = SparseMoE(config).eval()
    hidden = t.zeros(2, 6, 8)
    output = moe(hidden, capacity_factor=1.0)
    assert output.capacity.requested_counts[0] == 12, (
        "With router_bias_init=20 and all-zero inputs, every token must choose expert 0: is the bias set in __init__?"
    )
    assert output.capacity.kept_counts[0] == 4, "Each six-token sequence has room for ceil(6 / 3) = 2 tokens per expert."
    assert output.capacity.dropped_count == 8
    assert int(output.combined_weight.eq(0).sum()) == 8, (
        "Dropped tokens must be observable; silently rerouting them would change Switch-style capacity semantics."
    )
    config = solutions.MoEConfig(
        d_model=8, n_heads=2, n_experts=3, d_expert=12, router_bias_init=20, capacity_factor=0.5
    )
    output = SparseMoE(config).eval()(hidden)
    assert output.capacity.kept_counts[0] == 2, (
        "Without a capacity_factor argument, use config.capacity_factor (here 0.5, so one slot per sequence); None isn't unlimited here."
    )
    print("All tests in `test_capacity_drop_accounting_is_visible` passed!")


def test_sparse_moe_ignores_masked_tokens(SparseMoE: type | None = None):
    solutions = _solutions()
    SparseMoE = SparseMoE or solutions.SparseMoE
    t.manual_seed(17)
    moe = SparseMoE(solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=12, router_bias_init=1.0)).eval()
    hidden = t.randn(2, 6, 8)
    mask = t.tensor([[False, False, True, False, True, True], [True, False, False, True, False, True]])
    output = moe(hidden, token_mask=mask, capacity_factor=1.0)
    assert int(output.capacity.requested_counts.sum()) == 6 and output.capacity.capacity == 1, (
        "Pass token_mask to compute_capacity_state: masked tokens take no slots and don't count towards the capacity."
    )
    t.testing.assert_close(output.output[~mask], t.zeros(6, 8), msg="A masked token gets nothing from the experts.")
    probabilities, logits = output.router.probabilities[mask], output.router.logits[mask]
    t.testing.assert_close(
        output.load_balancing_loss, solutions.load_balancing_loss(probabilities, output.router.topk_indices[mask]),
        msg="Pass token_mask to load_balancing_loss.",
    )
    t.testing.assert_close(output.router_z_loss, solutions.router_z_loss(logits), msg="Pass token_mask to router_z_loss.")
    print("All tests in `test_sparse_moe_ignores_masked_tokens` passed!")


def test_coherent_expert_permutation_is_invariant(permute_moe_experts: Callable | None = None):
    solutions = _solutions()
    permute_moe_experts = permute_moe_experts or solutions.permute_moe_experts
    t.manual_seed(3)
    config = solutions.MoEConfig(d_model=8, n_heads=2, n_experts=3, d_expert=10, top_k=2)
    original = solutions.SparseMoE(config).eval()
    permutation = (2, 0, 1)
    permuted = permute_moe_experts(original, permutation).eval()
    for new, old in enumerate(permutation):
        t.testing.assert_close(permuted.router.weight[new], original.router.weight[old], msg=(
            f"New router row {new} must be old row {old}: the relabelling has to actually happen."
        ))
        t.testing.assert_close(
            permuted.expert_mlps.experts[new][0].weight, original.expert_mlps.experts[old][0].weight,
            msg=f"New expert {new} must be old expert {old}.",
        )
    hidden = t.randn(2, 5, 8)
    t.testing.assert_close(
        original(hidden, capacity_factor=float("inf")).output,
        permuted(hidden, capacity_factor=float("inf")).output,
        rtol=1e-5,
        atol=1e-6,
        msg="Permuting router rows without the corresponding experts is not a valid expert-label symmetry.",
    )
    print("All tests in `test_coherent_expert_permutation_is_invariant` passed!")


def test_causal_attention_has_no_future_leakage(CausalSelfAttention: type | None = None):
    solutions = _solutions()
    CausalSelfAttention = CausalSelfAttention or solutions.CausalSelfAttention
    t.manual_seed(4)
    config = solutions.MoEConfig(d_model=8, n_heads=2)
    attention = CausalSelfAttention(config).eval()
    hidden = t.randn(2, 6, 8)
    changed = hidden.clone()
    changed[:, -1] += 10_000
    first, _ = attention(hidden)
    second, _ = attention(changed)
    t.testing.assert_close(first[:, :-1], second[:, :-1], rtol=1e-5, atol=1e-5)
    print("All tests in `test_causal_attention_has_no_future_leakage` passed!")


def test_finite_capacity_decoder_has_prefix_and_batch_invariance(
    SparseMoETransformer: type | None = None,
):
    solutions = _solutions()
    SparseMoETransformer = SparseMoETransformer or solutions.SparseMoETransformer
    t.manual_seed(404)
    config = solutions.MoEConfig(
        d_model=12,
        n_heads=3,
        d_expert=18,
        max_seq_len=20,
        capacity_factor=0.75,
        router_bias_init=8.0,
    )
    model = SparseMoETransformer(config).eval()
    first = t.tensor([[0, 4, 1, 4, 2, 5, 3, 4, 1, 4]])
    changed_suffix = first.clone()
    changed_suffix[:, 6:] = t.tensor([[1, 8, 2, 7]])
    mask = first.ge(solutions.REGIME_TOKEN_OFFSET) & first.lt(solutions.DATA_TOKEN_OFFSET)
    changed_mask = changed_suffix.ge(solutions.REGIME_TOKEN_OFFSET) & changed_suffix.lt(
        solutions.DATA_TOKEN_OFFSET
    )
    first_output = model(first, capacity_factor=0.75, moe_token_mask=mask)
    changed_output = model(
        changed_suffix,
        capacity_factor=0.75,
        moe_token_mask=changed_mask,
    )
    t.testing.assert_close(
        first_output.logits[:, :6],
        changed_output.logits[:, :6],
        rtol=0,
        atol=0,
        msg="Changing a future suffix must not alter finite-capacity decoder logits.",
    )
    assert t.equal(
        first_output.moe_outputs[0].capacity.keep_mask[:, :6],
        changed_output.moe_outputs[0].capacity.keep_mask[:, :6],
    )

    unrelated = t.tensor([[0, 8, 3, 7, 3, 6, 2, 7, 1, 7]])
    batched_tokens = t.cat([first, unrelated])
    batched_mask = batched_tokens.ge(solutions.REGIME_TOKEN_OFFSET) & batched_tokens.lt(
        solutions.DATA_TOKEN_OFFSET
    )
    batched = model(
        batched_tokens,
        capacity_factor=0.75,
        moe_token_mask=batched_mask,
    )
    t.testing.assert_close(
        first_output.logits[0],
        batched.logits[0],
        rtol=1e-6,
        atol=1e-6,
        msg="An unrelated batch row must not alter finite-capacity decoder logits.",
    )
    assert t.equal(
        first_output.moe_outputs[0].capacity.keep_mask[0],
        batched.moe_outputs[0].capacity.keep_mask[0],
    )
    print("All tests in `test_finite_capacity_decoder_has_prefix_and_batch_invariance` passed!")


def test_moe_transformer_block_shapes(MoETransformerBlock: type | None = None):
    solutions = _solutions()
    MoETransformerBlock = MoETransformerBlock or solutions.MoETransformerBlock
    t.manual_seed(41)
    config = solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18)
    block = MoETransformerBlock(config).eval()
    hidden = t.randn(2, 5, config.d_model)
    mask = t.tensor([[True, False, True, False, True]]).expand(2, -1)
    output, moe = block(hidden, token_mask=mask, capacity_factor=math.inf)
    assert output.shape == hidden.shape
    assert moe.output.shape == hidden.shape
    with t.no_grad():
        attention_output, _ = block.attention(block.attention_norm(hidden))
        expected_logits = block.moe.router(block.moe_norm(hidden + attention_output)).reshape(-1, config.n_experts)
    t.testing.assert_close(moe.router.logits.reshape(-1, config.n_experts), expected_logits, msg=(
        "The MoE reads moe_norm(hidden + attention output)."
    ))
    t.testing.assert_close(output, hidden + attention_output + moe.output, msg=(
        "Both sublayers write to the residual stream: the block returns hidden + attention output + MoE output."
    ))
    # Every argument has to reach the MoE. Without this, an ablation could silently remove nothing.
    middle = hidden + attention_output
    for setting in ({"token_mask": mask}, {"capacity_factor": 0.5}, {"ablate_experts": (0, 2)}):
        with t.no_grad():
            output, _ = block(hidden, **setting)
            expected = middle + block.moe(block.moe_norm(middle), **setting).output
        t.testing.assert_close(output, expected, msg=f"The block has to pass `{next(iter(setting))}` on to the MoE.")
    print("All tests in `test_moe_transformer_block_shapes` passed!")


def test_complete_model_uses_positions_and_passes_every_argument(SparseMoETransformer: type | None = None):
    solutions = _solutions()
    SparseMoETransformer = SparseMoETransformer or solutions.SparseMoETransformer
    t.manual_seed(5)
    config = solutions.MoEConfig(d_model=16, n_heads=4, n_layers=2, d_expert=24, max_seq_len=20, router_bias_init=0.5)
    model = SparseMoETransformer(config).eval()
    t.testing.assert_close(
        model.position_embedding.weight.detach(), solutions.sinusoidal_position_table(20, 16),
        msg="Positions come from sinusoidal_position_table; Part 4's numbers depend on it.",
    )
    assert not model.position_embedding.weight.requires_grad, "The position table is fixed: freeze it."
    tokens = t.randint(0, config.vocab_size, (3, 9))
    mask = t.rand(3, 9).lt(0.7)
    for settings in ({}, {"token_mask": mask}, {"capacity_factor": 0.5}, {"ablate_experts": (0, 2)}):
        hidden = model.token_embedding(tokens) + solutions.sinusoidal_position_table(20, 16)[:9]
        moe_outputs = []
        for block in model.blocks:
            hidden, moe_output = block(hidden, **settings)
            moe_outputs.append(moe_output)
        given = {("moe_token_mask" if name == "token_mask" else name): value for name, value in settings.items()}
        output = model(tokens, **given)
        t.testing.assert_close(output.logits, model.lm_head(model.final_norm(hidden)), msg=(
            f"Wrong logits with {list(given) or 'the default arguments'}. Check the positions, the order of the blocks, "
            "the final norm, and that each argument reaches every block."
        ))
        assert len(output.moe_outputs) == 2
        for ours, expected in zip(output.moe_outputs, moe_outputs):
            t.testing.assert_close(ours.output, expected.output, msg="moe_outputs holds each block's MoE output, in order.")
    print("All tests in `test_complete_model_uses_positions_and_passes_every_argument` passed!")


def test_cached_and_full_passes_agree(CachedMoETransformer: type | None = None):
    solutions = _solutions()
    CachedMoETransformer = CachedMoETransformer or solutions.CachedMoETransformer
    t.manual_seed(5)
    config = solutions.MoEConfig(d_model=16, n_heads=4, d_expert=24, max_seq_len=20)
    model = CachedMoETransformer(config).eval()
    tokens = t.randint(0, config.vocab_size, (2, 7))
    full = model(tokens, capacity_factor=float("inf")).logits
    caches = None
    pieces = []
    for position in range(tokens.shape[1]):
        output = model(
            tokens[:, position : position + 1],
            caches=caches,
            use_cache=True,
            capacity_factor=float("inf"),
        )
        pieces.append(output.logits)
        caches = output.caches
    cached = t.cat(pieces, dim=1)
    t.testing.assert_close(cached, full, rtol=2e-5, atol=2e-5)
    print("All tests in `test_cached_and_full_passes_agree` passed!")


def test_finite_capacity_resets_per_chunk_and_unbounded_greedy_is_exact(
    CachedMoETransformer: type | None = None,
):
    solutions = _solutions()
    CachedMoETransformer = CachedMoETransformer or solutions.CachedMoETransformer
    t.manual_seed(6)
    config = solutions.MoEConfig(
        d_model=12,
        n_heads=3,
        d_expert=18,
        max_seq_len=20,
        router_bias_init=20.0,
    )
    model = CachedMoETransformer(config).eval()
    tokens = t.randint(0, config.vocab_size, (2, 6))
    full = model(tokens, capacity_factor=1.0)
    caches = None
    chunked_weights = []
    for position in range(tokens.shape[1]):
        output = model(
            tokens[:, position : position + 1],
            caches=caches,
            use_cache=True,
            capacity_factor=1.0,
        )
        chunked_weights.append(output.moe_outputs[0].combined_weight)
        caches = output.caches
    assert int(full.moe_outputs[0].combined_weight.ne(0).sum()) == 4, (
        "The router bias sends every token to expert 0, which has 2 slots per 6-token row: 4 tokens kept in all."
    )
    assert int(t.cat(chunked_weights, dim=1).ne(0).sum()) == 12, (
        "Without an explicit routing-state cache, each sequence starts a fresh causal quota in every forward chunk."
    )

    prompt = tokens[:1, :3]
    generated = model.greedy_generate(prompt, max_new_tokens=3)
    manual = prompt
    for _ in range(3):
        next_token = model(manual, capacity_factor=math.inf).logits[:, -1:].argmax(dim=-1)
        manual = t.cat([manual, next_token], dim=1)
    assert t.equal(generated, manual)
    print("All tests in `test_finite_capacity_resets_per_chunk_and_unbounded_greedy_is_exact` passed!")


def test_malformed_caches_are_rejected(CachedMoETransformer: type | None = None):
    solutions = _solutions()
    CachedMoETransformer = CachedMoETransformer or solutions.CachedMoETransformer
    config = solutions.MoEConfig(d_model=12, n_heads=3, n_layers=2, d_expert=18, max_seq_len=20)
    model = CachedMoETransformer(config).eval()
    tokens = t.randint(0, config.vocab_size, (2, 2))
    valid = model(tokens[:, :1], use_cache=True, capacity_factor=math.inf).caches
    assert valid is not None
    # Only the error type counts: word the messages as you like.
    with pytest.raises(ValueError):
        model(tokens[:, 1:], caches=(valid[0], None), use_cache=True)
    with pytest.raises(ValueError):
        bad_value = valid[0][1][..., :-1]
        model(tokens[:, 1:], caches=((valid[0][0], bad_value), valid[1]), use_cache=True)
    with pytest.raises(ValueError):
        bad_key = valid[0][0][:1]
        model(tokens[:, 1:], caches=((bad_key, bad_key.clone()), valid[1]), use_cache=True)
    with pytest.raises(ValueError):
        shorter = tuple(tensor[..., :0, :] for tensor in valid[1])
        model(tokens[:, 1:], caches=(valid[0], shorter), use_cache=True)
    with pytest.raises(ValueError):
        model.greedy_generate(tokens, max_new_tokens=config.max_seq_len)
    print("All tests in `test_malformed_caches_are_rejected` passed!")


def test_force_expert_sends_every_token_there_and_undoes_itself(force_expert: Callable | None = None):
    solutions = _solutions()
    force_expert = force_expert or solutions.force_expert
    t.manual_seed(8)
    model = solutions.SparseMoETransformer(solutions.MoEConfig(d_model=12, n_heads=3, n_layers=2, d_expert=18, max_seq_len=20)).eval()
    tokens = t.randint(0, 15, (3, 7))
    before = model(tokens, capacity_factor=math.inf).logits
    for expert in range(3):
        with force_expert(model, expert):
            output = model(tokens, capacity_factor=math.inf)
        for layer, moe in enumerate(output.moe_outputs):
            assert bool(moe.router.topk_indices.eq(expert).all()), f"Layer {layer} sent some tokens to another expert than {expert}."
            assert bool(moe.router.topk_gates.gt(0.999).all()), "With logits 30 and -30 the gate is practically 1."
    try:
        with force_expert(model, 0):
            raise KeyError
    except KeyError:
        pass
    t.testing.assert_close(model(tokens, capacity_factor=math.inf).logits, before, msg=(
        "Remove the hooks when the block ends, also after an error (try/finally)."
    ))
    print("All tests in `test_force_expert_sends_every_token_there_and_undoes_itself` passed!")


def test_regime_dataset_is_exact_and_causal(make_regime_sequences: Callable | None = None):
    solutions = _solutions()
    make_regime_sequences = make_regime_sequences or solutions.make_regime_sequences
    regimes = t.tensor([0, 1, 2])
    starts = t.tensor([2, 2, 2])
    sequences = make_regime_sequences(regimes, starts, 5)
    assert sequences.tolist() == [
        [0, 6, 1, 6, 1, 6, 1, 6, 1, 6],
        [0, 6, 2, 7, 2, 8, 2, 4, 2, 5],
        [0, 6, 3, 5, 3, 4, 3, 8, 3, 7],
    ]
    assert sequences[:, 0].eq(solutions.BOS_TOKEN).all()
    mixed = make_regime_sequences(t.tensor([[0, 1, 2, 1], [2, 2, 0, 1]]), t.tensor([2, 0]), 5)
    assert mixed.tolist() == [[0, 6, 1, 6, 2, 7, 3, 6, 2, 7], [0, 4, 3, 8, 3, 7, 1, 7, 2, 8]], (
        "With a (batch, transitions) schedule, each transition uses its own operation, not the row's first one."
    )
    print("All tests in `test_regime_dataset_is_exact_and_causal` passed!")


def test_next_token_objective_grades_only_operations(
    next_token_loss: Callable | None = None,
):
    solutions = _solutions()
    next_token_loss = next_token_loss or solutions.next_token_loss
    sequences = solutions.make_regime_sequences(t.tensor([0, 1, 2]), t.tensor([1, 2, 3]), 5)
    logits = t.full((3, sequences.shape[1] - 1, 15), -20.0)
    targets = sequences[:, 1:]
    inputs = sequences[:, :-1]
    operation_mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
    rows, columns = t.nonzero(operation_mask, as_tuple=True)
    logits[rows, columns, targets[rows, columns]] = 20.0
    logits[~operation_mask, 14] = 20.0
    assert float(next_token_loss(logits, sequences)) < 1e-6, (
        "Only predictions immediately after operation tokens should enter the controlled task loss."
    )
    random_logits = t.randn(logits.shape, generator=t.Generator().manual_seed(3))
    expected = -random_logits.log_softmax(-1)[rows, columns, targets[rows, columns]].mean()
    t.testing.assert_close(next_token_loss(random_logits, sequences), expected, msg=(
        "The task loss is the mean over every operation token: copy, successor and predecessor alike."
    ))
    print("All tests in `test_next_token_objective_grades_only_operations` passed!")


def test_chance_baselines_match_evaluator_support():
    solutions = _solutions()
    assert solutions.TASK_EVALUATOR_SUPPORT == tuple(range(solutions.MoEConfig().vocab_size))
    assert solutions.TASK_CHANCE_ACCURACY == pytest.approx(1 / 15)
    # Three operations, every one present: with four data tokens the three operations are a permutation, so a
    # prefix-only guesser is right 1/3, 1/2 and 1 of the time at the three positions (mean 11/18).
    assert solutions.prefix_only_operation_accuracy(4) == pytest.approx(11 / 18)
    # The lesson's 9-token rows: 5,796 operation strings; the best prefix-only guess is right 36.36% of the time.
    assert solutions.prefix_only_operation_accuracy(9) == pytest.approx(0.36361, abs=1e-5)
    print("All tests in `test_chance_baselines_match_evaluator_support` passed!")

def test_disjoint_streams_are_unique_and_genuinely_mixed():
    solutions = _solutions()
    config = solutions.TrainingConfig(steps=4, batch_size=9, train_data_tokens=9, seed=42)
    streams = solutions.build_disjoint_mixed_streams(
        config,
        seed=config.seed,
        device=t.device("cpu"),
        make_sequences=solutions.make_regime_sequences,
        dev_examples=12,
        final_test_examples=15,
    )
    train = streams.train_batches.reshape(-1, streams.train_batches.shape[-1])
    split_sets = [
        solutions.sequence_signatures(train),
        solutions.sequence_signatures(streams.dev_sequences),
        solutions.sequence_signatures(streams.final_test_sequences),
    ]
    assert split_sets[0].isdisjoint(split_sets[1])
    assert split_sets[0].isdisjoint(split_sets[2])
    assert split_sets[1].isdisjoint(split_sets[2])
    for sequences in (train, streams.dev_sequences, streams.final_test_sequences):
        operations = solutions.operation_rows(sequences)
        assert all(bool(operations.eq(regime).any(dim=1).all()) for regime in range(3)), (
            "Every training and evaluation row must contain copy, successor, and predecessor events."
        )

    calls = []

    def recording_builder(regimes, starts, n_data_tokens, modulus=5):
        calls.append(regimes.shape)
        return solutions.make_regime_sequences(regimes, starts, n_data_tokens, modulus)

    solutions.build_disjoint_mixed_streams(
        config, seed=config.seed, device=t.device("cpu"), make_sequences=recording_builder,
        dev_examples=12, final_test_examples=15,
    )
    assert calls, "The streams must be built with the sequence builder you pass in, not a copy hidden in utils."
    print("All tests in `test_disjoint_streams_are_unique_and_genuinely_mixed` passed!")

def test_factorial_models_clone_identical_sparse_initialization_and_align_dense():
    solutions = _solutions()
    config = solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18)
    sparse, dense = solutions.clone_factorial_models(config, seed=123, model_class=solutions.SparseMoETransformer)
    state_dicts = [model.state_dict() for model in sparse.values()]
    for key in state_dicts[0]:
        for state_dict in state_dicts[1:]:
            t.testing.assert_close(state_dicts[0][key], state_dict[key], rtol=0, atol=0)
    base = sparse["aux+z"]
    t.testing.assert_close(dense.token_embedding.weight, base.token_embedding.weight, rtol=0, atol=0)
    t.testing.assert_close(
        dense.blocks[0].ffn[0].weight,
        base.blocks[0].moe.expert_mlps.experts[0][0].weight,
        rtol=0,
        atol=0,
    )
    assert set(sparse) == {"aux+z", "aux-only", "z-only", "neither"}

    class MarkedModel(solutions.SparseMoETransformer):
        pass

    marked, _ = solutions.clone_factorial_models(config, seed=123, model_class=MarkedModel)
    assert all(type(model) is MarkedModel for model in marked.values()), (
        "The four conditions must be built from the model class you pass in."
    )
    print("All tests in `test_factorial_models_clone_identical_sparse_initialization_and_align_dense` passed!")

def test_measured_ffn_accounting_matches_slots_and_keeps_router_overhead_separate(
    measured_compute_accounting: Callable | None = None,
):
    solutions = _solutions()
    measured_compute_accounting = measured_compute_accounting or solutions.measured_compute_accounting
    config = solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18)
    model = solutions.SparseMoETransformer(config).eval()
    regimes = t.tensor([[0, 1, 2, 0, 1, 2]]).repeat(9, 1)
    sequences = solutions.make_regime_sequences(regimes, t.arange(9).remainder(5), 7)
    inputs = sequences[:, :-1]
    mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
    output = model(inputs, capacity_factor=1.0, moe_token_mask=mask)
    accounting = measured_compute_accounting(model, output.moe_outputs[0], mask)
    assert accounting["active_operation_tokens"] == 54
    assert accounting["router_evaluated_positions"] == 117
    assert accounting["sparse_executed_ffn_slots"] == 54
    assert accounting["dense_executed_ffn_slots"] == 54
    assert accounting["sparse_ffn_matmul_flops"] == accounting["dense_ffn_matmul_flops"]
    assert accounting["sparse_router_matmul_flops"] == 2 * 117 * 12 * 3
    assert accounting["sparse_router_matmul_flops"] > 2 * 54 * 12 * 3, (
        "The router linear layer runs on every input position, not only the 54 positions admitted to experts."
    )
    print("All tests in `test_measured_ffn_accounting_matches_slots_and_keeps_router_overhead_separate` passed!")


def test_router_probe_recovers_known_histograms(
    fit_router_probe: Callable | None = None,
    predict_router_probe: Callable | None = None,
):
    solutions = _solutions()
    fit_router_probe = fit_router_probe or solutions.fit_router_probe
    predict_router_probe = predict_router_probe or solutions.predict_router_probe
    features = t.eye(3).repeat_interleave(4, dim=0)
    labels = t.arange(3).repeat_interleave(4)
    weights = fit_router_probe(features, labels)
    predictions = predict_router_probe(features, weights)
    assert predictions.eq(labels).all()
    shifted_labels = (labels + 1) % 3  # now the largest feature is never the right class
    predictions = predict_router_probe(features, fit_router_probe(features, shifted_labels))
    assert predictions.eq(shifted_labels).all(), "The guess is the argmax of the fitted scores, not of the raw features."
    print("All tests in `test_router_probe_recovers_known_histograms` passed!")


def test_delexicalized_router_probe_hides_current_operation_token(
    delexicalized_router_event_features: Callable | None = None,
):
    solutions = _solutions()
    delexicalized_router_event_features = (
        delexicalized_router_event_features or solutions.delexicalized_router_event_features
    )
    t.manual_seed(91)
    model = solutions.SparseMoETransformer(
        solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18, max_seq_len=20)
    ).eval()
    operations = t.tensor(
        [
            [0, 1, 2, 0],
            [1, 1, 2, 0],
            [2, 1, 2, 0],
        ]
    )
    sequences = solutions.make_regime_sequences(operations, t.tensor([2, 2, 2]), 5)
    features, labels = delexicalized_router_event_features(model, sequences)
    events_per_row = operations.shape[1]
    first_event_ids = t.arange(3) * events_per_row
    assert labels[first_event_ids].tolist() == [0, 1, 2]
    t.testing.assert_close(
        features[first_event_ids],
        features[first_event_ids[0]].expand(3, -1),
        rtol=1e-6,
        atol=1e-7,
        msg="Matched prefixes must have identical probe features after hiding the current operation token.",
    )
    # The same must hold at every event, not only the first one in a row.
    inputs = sequences[:, :-1]
    rows, positions = t.nonzero(
        inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET), as_tuple=True
    )
    for event, (row, position) in enumerate(zip(rows.tolist(), positions.tolist())):
        swapped = sequences.clone()
        swapped[row, position] = solutions.REGIME_TOKEN_OFFSET + (int(labels[event]) + 1) % 3
        swapped_features, swapped_labels = delexicalized_router_event_features(model, swapped)
        assert int(swapped_labels[event]) == (int(labels[event]) + 1) % 3, "labels are the current operations"
        t.testing.assert_close(features[event], swapped_features[event], rtol=1e-6, atol=1e-7, msg=(
            f"Event {event} (row {row}, position {position}) leaks its own operation token into its feature."
        ))
    # Hide the current operation and nothing else: earlier operations are context the probe may read.
    for event, (row, position) in enumerate(zip(rows.tolist(), positions.tolist())):
        hidden_once = inputs[row : row + 1].clone()
        hidden_once[0, position] = solutions.BOS_TOKEN
        with t.inference_mode():
            router = model(hidden_once, capacity_factor=math.inf).moe_outputs[-1].router
        t.testing.assert_close(features[event], router.probabilities[0, position], rtol=1e-5, atol=1e-6, msg=(
            f"Event {event} (row {row}, position {position}): replace only the current operation token with BOS_TOKEN. "
            "Earlier operations are the context the probe is allowed to read."
        ))
    print("All tests in `test_delexicalized_router_probe_hides_current_operation_token` passed!")


def _direct_loss_by_operation(model, sequences, capacity_factor, ablate_experts=()):
    """Mean cross-entropy after each operation token, one token at a time: the definition, written out."""

    solutions = _solutions()
    inputs, targets = sequences[:, :-1], sequences[:, 1:]
    mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
    with t.no_grad():
        logits = model(
            inputs, capacity_factor=capacity_factor, ablate_experts=ablate_experts, moe_token_mask=mask
        ).logits
    totals, counts = [0.0, 0.0, 0.0], [0, 0, 0]
    for row in range(inputs.shape[0]):
        for position in range(inputs.shape[1]):
            if bool(mask[row, position]):
                operation = int(inputs[row, position]) - solutions.REGIME_TOKEN_OFFSET
                log_probs = logits[row, position].log_softmax(-1)
                totals[operation] += -float(log_probs[int(targets[row, position])])
                counts[operation] += 1
    return t.tensor([total / count for total, count in zip(totals, counts)])


def test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(
    next_token_loss_by_regime: Callable | None = None,
):
    solutions = _solutions()
    next_token_loss_by_regime = next_token_loss_by_regime or solutions.next_token_loss_by_regime
    regimes = t.tensor([[0, 1, 2, 0], [1, 2, 0, 1], [2, 2, 0, 1]])
    sequences = solutions.make_regime_sequences(regimes, t.tensor([0, 3, 4]), 5)
    uniform = t.zeros(3, sequences.shape[1] - 1, solutions.VOCAB_SIZE)
    t.testing.assert_close(
        next_token_loss_by_regime(uniform, sequences), t.full((3,), math.log(15)),
        msg="Uniform logits over 15 tokens cost log(15) nats per graded token, for every operation.",
    )
    t.manual_seed(3)
    logits = t.randn(3, sequences.shape[1] - 1, solutions.VOCAB_SIZE)
    inputs, targets = sequences[:, :-1], sequences[:, 1:]
    expected = []
    for operation in range(3):
        mask = inputs.eq(solutions.REGIME_TOKEN_OFFSET + operation)
        expected.append(F.cross_entropy(logits[mask], targets[mask]))
    t.testing.assert_close(
        next_token_loss_by_regime(logits, sequences), t.stack(expected),
        msg="Entry k is the mean cross-entropy of the predictions made at operation-k tokens (and only there).",
    )
    print("All tests in `test_next_token_loss_by_regime_matches_tokenwise_cross_entropy` passed!")


def test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(
    expert_ablation_loss_map: Callable | None = None,
):
    solutions = _solutions()
    expert_ablation_loss_map = expert_ablation_loss_map or solutions.expert_ablation_loss_map
    t.manual_seed(9)
    # Capacity 0.5 drops tokens, so a map measured at unbounded capacity would differ from one at the model's own.
    model = solutions.SparseMoETransformer(
        solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18, max_seq_len=20, capacity_factor=0.5, router_bias_init=1.0)
    ).eval()
    regimes = t.tensor([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 0, 1, 2], [2, 1, 1, 0]])
    sequences = solutions.make_regime_sequences(regimes, t.tensor([0, 1, 2, 3, 4]), 5)
    result = expert_ablation_loss_map(model, sequences)
    assert result.intact_loss.shape == (3,), "intact_loss has one entry per operation"
    assert result.loss_change.shape == (3, 3), "loss_change is (operations, experts)"
    intact = _direct_loss_by_operation(model, sequences, 0.5)
    t.testing.assert_close(result.intact_loss, intact, rtol=1e-5, atol=1e-5, msg=(
        "intact_loss must be measured at the model's own capacity_factor, the setting its accuracy is reported at, "
        "with moe_token_mask True at the operation tokens and nowhere else."
    ))
    for expert in range(3):
        ablated = _direct_loss_by_operation(model, sequences, 0.5, (expert,))
        t.testing.assert_close(result.loss_change[:, expert], ablated - intact, rtol=1e-5, atol=1e-5, msg=(
            "loss_change[k, e] is operation k's loss with expert e removed minus its intact loss, both at the "
            "model's capacity_factor (column e is expert e)."
        ))
    t.testing.assert_close(
        expert_ablation_loss_map(model, sequences, capacity_factor=math.inf).loss_change[:, 0],
        _direct_loss_by_operation(model, sequences, math.inf, (0,)) - _direct_loss_by_operation(model, sequences, math.inf),
        rtol=1e-5, atol=1e-5, msg="An explicit capacity_factor overrides the model's own.",
    )
    print("All tests in `test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity` passed!")


def test_closed_road_block_sends_attention_only_to_the_experts(ClosedRoadBlock: type | None = None):
    solutions = _solutions()
    ClosedRoadBlock = ClosedRoadBlock or solutions.ClosedRoadBlock
    t.manual_seed(13)
    config = solutions.MoEConfig(d_model=12, n_heads=3, d_expert=18, capacity_factor=math.inf)
    block = ClosedRoadBlock(config).eval()
    assert set(block.state_dict()) == set(solutions.MoETransformerBlock(config).state_dict()), (
        "ClosedRoadBlock must have exactly the parameters of MoETransformerBlock: only the wiring changes."
    )
    hidden = t.randn(2, 5, config.d_model)
    with t.no_grad():
        output, _ = block(hidden, ablate_experts=(0, 1, 2))
    t.testing.assert_close(output, hidden, rtol=0, atol=0, msg=(
        "With every expert removed nothing may reach the residual stream: attention's output must go only into "
        "the MoE's input, never straight into the residual."
    ))
    with t.no_grad():
        attention_output, _ = block.attention(block.attention_norm(hidden))
        expected_logits = block.moe.router(block.moe_norm(hidden + attention_output)).reshape(-1, config.n_experts)
        output, moe = block(hidden)
    t.testing.assert_close(moe.router.logits.reshape(-1, config.n_experts), expected_logits, msg=(
        "The router and experts must read moe_norm(hidden + attention output): attention still informs the experts."
    ))
    t.testing.assert_close(output, hidden + moe.output, msg="The block adds only the MoE's output to the residual.")
    mask = t.tensor([[True, False, True, True, True]]).expand(2, -1)
    for setting in ({"token_mask": mask}, {"capacity_factor": 0.5}, {"ablate_experts": (0, 2)}):
        with t.no_grad():
            output, _ = block(hidden, **setting)
            expected = hidden + block.moe(block.moe_norm(hidden + attention_output), **setting).output
        t.testing.assert_close(output, expected, msg=f"The block has to pass `{next(iter(setting))}` on to the MoE.")
    print("All tests in `test_closed_road_block_sends_attention_only_to_the_experts` passed!")

def test_plant_operation_router_sends_each_operation_to_its_own_expert(
    plant_operation_router: Callable | None = None,
):
    solutions = _solutions()
    plant_operation_router = plant_operation_router or solutions.plant_operation_router
    t.manual_seed(5)
    model = solutions.SparseMoETransformer(solutions.MoEConfig(max_seq_len=40)).eval()
    model = plant_operation_router(model)
    regimes = t.tensor([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 0, 1, 2]])
    sequences = solutions.make_regime_sequences(regimes, t.tensor([0, 1, 2, 3]), 5)
    inputs = sequences[:, :-1]
    mask = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
    route = model(inputs, capacity_factor=float("inf"), moe_token_mask=mask).moe_outputs[-1].router
    hard = route.topk_indices[..., 0]
    operation = inputs - solutions.REGIME_TOKEN_OFFSET
    assert t.equal(hard[mask], operation[mask]), (
        "Every operation token must go to the expert with the same index: copy -> 0, successor -> 1, predecessor -> 2."
    )
    margin = route.probabilities.detach()[mask].topk(2, dim=-1).values
    assert float((margin[:, 0] - margin[:, 1]).min()) > 0.9, "The planted router should be decisive, not a near-tie."
    router, embedding = model.blocks[0].moe.router, model.token_embedding.weight
    wanted_rows, wanted_tokens = t.zeros_like(router.weight), t.zeros(3, embedding.shape[1])
    for k, dim in enumerate(solutions.PLANTED_OPERATION_DIMS):
        wanted_rows[k, dim], wanted_tokens[k, dim] = 10.0, 5.0
    first = solutions.REGIME_TOKEN_OFFSET
    assert t.equal(router.weight, wanted_rows) and not router.bias.any(), (
        "Router row k is 10.0 on PLANTED_OPERATION_DIMS[k] and zero everywhere else, and every bias is zero."
    )
    assert t.equal(embedding[first : first + 3], wanted_tokens), (
        "The embedding of operation token k is 5.0 on PLANTED_OPERATION_DIMS[k] and zero everywhere else."
    )
    print("All tests in `test_plant_operation_router_sends_each_operation_to_its_own_expert` passed!")


def test_planted_specialists_behind_a_closed_road_lose_their_own_operation(
    train_road_condition: Callable | None = None,
):
    """Positive control: when the experts are the only road, removing one must cost exactly its operation."""

    solutions = _solutions()
    train_road_condition = train_road_condition or solutions.train_road_condition
    model, streams = train_road_condition(7, routing="planted", road="closed")
    result = solutions.expert_ablation_loss_map(model, streams.final_test_sequences)
    for operation in range(3):
        own = float(result.loss_change[operation, operation])
        assert own > 1.0, (
            f"Removing the {solutions.REGIME_NAMES[operation]} expert should cost that operation more than 1 nat "
            f"when attention can't reach the answer on its own; got {own:.3f}."
        )
        for other in range(3):
            if other != operation:
                assert float(result.loss_change[operation, other]) < 0.25, (
                    "Removing another operation's expert must leave this operation (almost) intact."
                )
    print("All tests in `test_planted_specialists_behind_a_closed_road_lose_their_own_operation` passed!")

def _tiny_granite_moe(seed: int = 0):
    """A randomly initialised 2-layer Granite-MoE (8 experts, top-2) built locally: no download."""
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    t.manual_seed(seed)
    config = GraniteMoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, num_local_experts=8, num_experts_per_tok=2, max_position_embeddings=64,
    )
    return GraniteMoeForCausalLM(config).eval()


def test_router_choices(router_choices) -> None:
    model = _tiny_granite_moe()
    tokens = t.randint(0, 64, (3, 10), generator=t.Generator().manual_seed(1))
    choices = router_choices(model, tokens, 1)
    assert choices.shape == (3, 10, 2), f"expected (batch, seq, top_k) = (3, 10, 2), got {tuple(choices.shape)}"
    captured = {}
    block = model.model.layers[1].block_sparse_moe
    handle = block.register_forward_hook(lambda module, inputs, output: captured.update(x=inputs[0]))
    with t.inference_mode():
        model(tokens)
    handle.remove()
    with t.no_grad():
        logits = t.nn.functional.linear(captured["x"].reshape(-1, 32), block.router.weight).float()
    expected = logits.topk(2, dim=-1).indices.reshape(3, 10, 2)
    assert t.equal(choices.sort(-1).values, expected.sort(-1).values), (
        "router_choices should return the top-k experts of the router of the requested layer"
    )

    # Left-pad a short text next to a long one: real tokens must be routed as if the padding weren't there.
    short = tokens[0, :4]
    padded = t.stack([t.cat([t.zeros(6, dtype=t.long), short]), tokens[1]])
    attention_mask = t.ones_like(padded)
    attention_mask[0, :6] = 0
    alone = router_choices(model, short[None], 1)[0]
    batched = router_choices(model, padded, 1, attention_mask)[0, 6:]
    assert t.equal(batched.sort(-1).values, alone.sort(-1).values), (
        "Pass attention_mask to the model: without it the real tokens attend to the padding, and their routes change."
    )
    print("All tests in `test_router_choices` passed!")


def test_ablate_experts(ablate_experts, router_choices) -> None:
    model = _tiny_granite_moe()
    tokens = t.randint(0, 64, (2, 12), generator=t.Generator().manual_seed(2))
    with t.inference_mode():
        intact = model(tokens).logits
    removed = [int(router_choices(model, tokens, 0)[0, 0, 0])]
    router = model.model.layers[0].block_sparse_moe.router
    with ablate_experts(model, 0, removed), t.inference_mode():
        ablated = model(tokens).logits
        choices = router_choices(model, tokens, 0)
    assert not (choices == removed[0]).any(), "an ablated expert must never be chosen"
    with t.inference_mode():
        after = model(tokens).logits
    t.testing.assert_close(after, intact, msg="leaving the `with` block must restore the model exactly")
    assert not t.allclose(ablated, intact), "removing an expert the first token uses should change the logits"
    # gates over the remaining experts still sum to one for every token
    gates = {}

    def store(module, inputs, output):
        gates.update(logits=output[0].float().clone(), w=output[1], index=output[2])

    with ablate_experts(model, 0, removed), t.inference_mode():
        handle = router.register_forward_hook(store)
        model(tokens)
        handle.remove()
    t.testing.assert_close(
        gates["w"].float().sum(-1), t.ones(gates["w"].shape[0]),
        msg="the gates of the experts each token still uses should be renormalised to sum to one",
    )
    removed_columns = t.isin(t.arange(gates["logits"].shape[-1]), t.tensor(removed))
    surviving = gates["logits"].masked_fill(removed_columns, -float("inf"))
    t.testing.assert_close(
        gates["w"].float(), surviving.gather(-1, gates["index"]).softmax(-1),
        msg="the gates are the softmax of the surviving experts' own router logits, not equal weights",
    )
    assert t.equal(gates["index"].sort(-1).values, surviving.topk(gates["index"].shape[-1], dim=-1).indices.sort(-1).values), (
        "each token should use the highest-scoring experts among those that are left"
    )
    # The next cell passes a single expert number.
    try:
        with ablate_experts(model, 0, removed[0]), t.inference_mode():
            single = model(tokens).logits
    except TypeError as error:
        raise AssertionError("`experts` can also be one expert number: ablate_experts(model, layer, 3).") from error
    t.testing.assert_close(single, ablated, msg="One expert number and a list with that number must do the same.")
    # Q3 removes eight experts at once: every one of them has to go.
    several = router_choices(model, tokens, 0).flatten().bincount(minlength=8).topk(4).indices.tolist()
    with ablate_experts(model, 0, several), t.inference_mode():
        choices = router_choices(model, tokens, 0)
    assert not t.isin(choices, t.tensor(several)).any(), "with a list of experts, none of them may be chosen"
    try:
        with ablate_experts(model, 0, removed):
            raise KeyError
    except KeyError:
        pass
    with t.inference_mode():
        after = model(tokens).logits
    t.testing.assert_close(after, intact, msg="Remove the hook after an error inside the block too (try/finally).")
    print("All tests in `test_ablate_experts` passed!")


def test_accuracy_without_experts(accuracy_without_experts: Callable | None = None):
    solutions = _solutions()
    accuracy_without_experts = accuracy_without_experts or solutions.accuracy_without_experts
    sequences = solutions.make_regime_sequences(t.randint(0, 3, (40, 8)), t.randint(0, 5, (40,)), 9)
    model = solutions.SparseMoETransformer(solutions.MoEConfig(max_seq_len=20)).eval()

    class Stub(t.nn.Module):
        """Right everywhere when intact, on copy tokens with some experts removed, on successor tokens with all removed."""

        config = model.config

        def forward(self, input_ids, *, ablate_experts=(), **kwargs):
            right = input_ids.lt(solutions.DATA_TOKEN_OFFSET)
            removed = set(ablate_experts)
            if removed:
                right = input_ids.eq(solutions.REGIME_TOKEN_OFFSET)
            if removed == {0, 1, 2}:
                right = input_ids.eq(solutions.REGIME_TOKEN_OFFSET + 1)
            guesses = t.where(right, sequences[:, 1:], 14)
            return solutions.ModelOutput(20.0 * F.one_hot(guesses, 15).float(), (None,))

    wanted = float(sequences[:, 2::2].eq(solutions.REGIME_TOKEN_OFFSET + 1).float().mean())
    assert accuracy_without_experts(Stub(), sequences) == pytest.approx(wanted, abs=1e-6), (
        "Remove all the experts in one forward pass (ablate_experts=range(n_experts)), then score with next_token_accuracy."
    )
    print("All tests in `test_accuracy_without_experts` passed!")


def test_capacity_switch_branches_share_one_first_stage(run_capacity_switch: Callable | None = None):
    solutions = _solutions()
    run_capacity_switch = run_capacity_switch or solutions.run_capacity_switch
    stages = {"tight": {"capacity_factor": 0.5}, "control": {"capacity_factor": math.inf}, "again": {"capacity_factor": 0.5}}
    runs = run_capacity_switch(7, stages, steps=6, probe_every=3)
    assert list(runs) == list(stages), "Return one list of rows per second stage, under its name."
    for name, rows in runs.items():
        assert [row["step"] for row in rows] == [0, 3, 6, 9, 12], (
            f"{name}: each list holds the first stage's rows, then the second stage's, with steps counted from the start."
        )
        assert rows[:3] == runs["control"][:3], "All the second stages must follow one and the same first stage."
    assert runs["tight"] == runs["again"], (
        "Two identical second stages must give identical rows. Start each from its own copy of the first-stage model."
    )
    longer = solutions.build_road_model(7, routing="planted", road="open", capacity_factor=math.inf, steps=6)
    first = solutions.train_stage(*longer, 7, capacity_factor=math.inf, steps=6, probe_every=3)
    control = solutions.train_stage(*longer, 7, capacity_factor=math.inf, steps=6, probe_every=3, start_step=6)
    assert runs["control"] == first + control, "The first stage trains the planted, open-road model at unlimited capacity."
    # Every second stage has to get its own arguments: compare with the same stage run by hand, at another seed.
    masked = {"capacity_factor": 0.5, "loss_fn": solutions.served_token_loss}
    runs = run_capacity_switch(19, {"tight": {"capacity_factor": 0.5}, "masked": masked}, steps=16, probe_every=16)
    model, streams = solutions.build_road_model(19, routing="planted", road="open", capacity_factor=math.inf, steps=16)
    first = solutions.train_stage(model, streams, 19, capacity_factor=math.inf, steps=16, probe_every=16)
    assert runs["tight"][:2] == first, "Build the model and its data from the `seed` you were given."
    for name, stage in (("tight", {"capacity_factor": 0.5}), ("masked", masked)):
        branch = copy.deepcopy(model)
        expected = solutions.train_stage(branch, streams, 19, start_step=16, steps=16, probe_every=16, **stage)
        assert runs[name][-1:] == expected, (
            f"The second stage has to train with the arguments it was given ({', '.join(stage)}): pass all of them to train_stage."
        )
    print("All tests in `test_capacity_switch_branches_share_one_first_stage` passed!")


def test_served_token_loss_skips_dropped_tokens(served_token_loss: Callable | None = None):
    solutions = _solutions()
    served_token_loss = served_token_loss or solutions.served_token_loss
    t.manual_seed(0)
    sequences = solutions.make_regime_sequences(t.randint(0, 3, (4, 8)), t.randint(0, 5, (4,)), 9)
    logits = t.randn(4, sequences.shape[1] - 1, 15, requires_grad=True)
    inputs = sequences[:, :-1]
    operations = inputs.ge(solutions.REGIME_TOKEN_OFFSET) & inputs.lt(solutions.DATA_TOKEN_OFFSET)
    t.testing.assert_close(served_token_loss(logits, sequences, operations), solutions.next_token_loss(logits, sequences), msg=(
        "If no operation token was dropped, this is the ordinary task loss."
    ))
    kept = operations.clone()
    kept[:, 2::4] = False  # every other operation token was dropped
    kept[0, 4:] = False  # and all but one in the first row, so the rows keep different numbers of tokens
    loss = served_token_loss(logits, sequences, kept)
    t.testing.assert_close(loss, F.cross_entropy(logits[kept], sequences[:, 1:][kept]), msg=(
        "Take one average over all the kept tokens together: no dropped tokens, and no average per row first."
    ))
    loss.backward()
    assert bool(logits.grad[~kept].eq(0).all()), "A dropped token must not push on the model at all."
    print("All tests in `test_served_token_loss_skips_dropped_tokens` passed!")
