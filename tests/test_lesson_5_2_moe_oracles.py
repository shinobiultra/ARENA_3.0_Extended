"""5.2 Mixture of experts: the lesson own immediate CPU oracles, run one by one on the solutions."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECTION = ROOT / 'chapter5_modern_architectures/exercises/part2_mixture_of_experts'
MODULE = 'chapter5_modern_architectures.exercises.part2_mixture_of_experts'



# Exclude historical trainability/full-publication tests: these are methods-only checks.
ORACLES=tuple(n.name for n in ast.parse((SECTION/'tests.py').read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name.startswith('test_') and len(n.args.args) == len(n.args.defaults))


@pytest.mark.parametrize('name',ORACLES)
def test_existing_independent_cpu_semantic_oracle(name):
    import torch
    previous_threads=torch.get_num_threads();previous_dtype=torch.get_default_dtype()
    try:
        torch.set_num_threads(1);torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(devices=[]):getattr(importlib.import_module(MODULE+'.tests'),name)()
    finally:
        torch.set_default_dtype(previous_dtype);torch.set_num_threads(previous_threads)


def _real_moe_parts():
    tests = importlib.import_module(MODULE + '.tests')
    solutions = importlib.import_module(MODULE + '.solutions')
    return tests, solutions


def test_router_choices_solution_passes_and_wrong_layer_fails():
    tests, solutions = _real_moe_parts()
    tests.test_router_choices(solutions.router_choices)

    def wrong_layer(model, tokens, layer):
        return solutions.router_choices(model, tokens, 1 - layer)

    with pytest.raises(AssertionError):
        tests.test_router_choices(wrong_layer)


def test_ablate_experts_solution_passes_and_zeroed_gates_fail():
    from contextlib import contextmanager

    import torch

    tests, solutions = _real_moe_parts()
    tests.test_ablate_experts(solutions.ablate_experts, solutions.router_choices)

    @contextmanager
    def zero_gates_after_choice(model, layer, experts):
        experts = [experts] if isinstance(experts, int) else list(experts)
        router = model.model.layers[layer].block_sparse_moe.router

        def hook(module, inputs, output):
            weights = output[1].clone()
            weights[torch.isin(output[2], torch.tensor(experts))] = 0
            return output[0], weights, output[2]

        handle = router.register_forward_hook(hook)
        try:
            yield model
        finally:
            handle.remove()

    leaked = []  # keep the inner manager alive, or garbage collection would run its cleanup

    @contextmanager
    def never_restored(model, layer, experts):
        manager = solutions.ablate_experts(model, layer, experts)
        manager.__enter__()
        leaked.append(manager)
        yield model

    for wrong in (zero_gates_after_choice, never_restored):
        with pytest.raises(AssertionError):
            tests.test_ablate_experts(wrong, solutions.router_choices)


def test_loss_by_regime_rejects_a_pooled_loss():
    import torch.nn.functional as F

    tests, solutions = _real_moe_parts()
    tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(solutions.next_token_loss_by_regime)

    def pooled(logits, sequences):  # one loss for every operation: hides which operation an expert serves
        return solutions.next_token_loss(logits, sequences).expand(3)

    with pytest.raises(AssertionError):
        tests.test_next_token_loss_by_regime_matches_tokenwise_cross_entropy(pooled)


def test_ablation_loss_map_rejects_unbounded_capacity_and_swapped_axes():
    import math

    tests, solutions = _real_moe_parts()
    tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(solutions.expert_ablation_loss_map)

    def unbounded(model, sequences, capacity_factor=None):  # the old mismatch: accuracy at 1.0, ablation at inf
        return solutions.expert_ablation_loss_map(model, sequences, capacity_factor=math.inf)

    def swapped(model, sequences, capacity_factor=None):
        result = solutions.expert_ablation_loss_map(model, sequences, capacity_factor)
        return type(result)(result.intact_loss, result.loss_change.T)

    for wrong in (unbounded, swapped):
        with pytest.raises(AssertionError):
            tests.test_expert_ablation_loss_map_matches_direct_runs_at_the_models_capacity(wrong)


def test_closed_road_block_rejects_the_open_block_and_a_block_without_attention():
    tests, solutions = _real_moe_parts()
    tests.test_closed_road_block_sends_attention_only_to_the_experts(solutions.ClosedRoadBlock)

    class SkipsAttention(solutions.MoETransformerBlock):
        def forward(self, hidden, *, past_kv=None, token_mask=None, capacity_factor=None, force_expert=None, ablate_experts=()):
            _, cache = self.attention(self.attention_norm(hidden), past_kv)
            moe = self.moe(self.moe_norm(hidden), token_mask=token_mask, capacity_factor=capacity_factor,
                           force_expert=force_expert, ablate_experts=ablate_experts)
            return hidden + moe.output, cache, moe

    for wrong in (solutions.MoETransformerBlock, SkipsAttention):
        with pytest.raises(AssertionError):
            tests.test_closed_road_block_sends_attention_only_to_the_experts(wrong)


def test_plant_operation_router_rejects_a_shifted_assignment():
    tests, solutions = _real_moe_parts()
    tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(solutions.plant_operation_router)

    def shifted(model):  # copy -> expert 1, successor -> expert 2, predecessor -> expert 0
        import torch

        solutions.plant_operation_router(model)
        router = model.blocks[0].moe.router
        with torch.no_grad():
            router.weight.copy_(router.weight.roll(1, dims=0))
        return model

    with pytest.raises(AssertionError):
        tests.test_plant_operation_router_sends_each_operation_to_its_own_expert(shifted)


def test_utils_never_swaps_in_reference_solutions():
    source = (SECTION / "utils.py").read_text()
    assert "solutions" not in source, "utils.py must take the learner's functions as arguments, never import solutions.py"
