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
