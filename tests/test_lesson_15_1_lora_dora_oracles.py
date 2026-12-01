"""15.1 LoRA and DoRA from scratch: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the tests use hand-worked matrices and a tiny randomly initialised GPT-Neo.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter15_peft_misalignment.exercises.part1_lora_dora"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def float32_default():
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float32)
    yield
    t.set_default_dtype(previous)


def variant(sol, name, old, new):
    """The solution function or class `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def names(fn):
    return list(inspect.signature(fn).parameters)


ALL = [
    name for name in dir(importlib.import_module(PART + ".tests")) if name.startswith("test_") and callable(getattr(importlib.import_module(PART + ".tests"), name))
]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


# --- Wrong variants: each must fail the test of the function it breaks ---------------------------------------------

WRONG = [
    ("lora_delta", "test_lora_delta", "(alpha / rank) * (lora_b @ lora_a)", "alpha * (lora_b @ lora_a)"),
    ("lora_delta", "test_lora_delta", "(alpha / rank) * (lora_b @ lora_a)", "(alpha / rank) * (lora_b @ lora_a).T"),
    ("LoRALinear", "test_lora_linear", "t.zeros(base.out_features, r,", "t.randn(base.out_features, r,"),
    ("LoRALinear", "test_lora_linear", "        base.requires_grad_(False)\n", ""),
    ("LoRALinear", "test_lora_linear", "return self.base(x) + (self.alpha / self.r) * (x @", "return self.base(x) + (x @"),
    ("LoRALinear", "test_lora_linear", "t.randn(r, base.in_features, device=weight.device, dtype=weight.dtype) / base.in_features**0.5", "t.zeros(r, base.in_features, device=weight.device, dtype=weight.dtype)"),
    ("LoRALinear", "test_lora_linear", "return self.base.weight + lora_delta(", "return lora_delta("),
    ("apply_lora", "test_apply_lora_and_count", "    model.requires_grad_(False)\n", ""),
    ("apply_lora", "test_apply_lora_and_count", "if name in targets and isinstance(child, nn.Linear)", "if isinstance(child, nn.Linear)"),
    ("count_trainable", "test_apply_lora_and_count", "sum(p.numel() for p in model.parameters() if p.requires_grad)", "sum(p.numel() for p in model.parameters())"),
    ("merge_all", "test_merge_all", "merged.weight.copy_(child.merged_weight())", "merged.weight.copy_(base.weight)"),
    ("merge_all", "test_merge_all", "if isinstance(child, LoRALinear):", "if False:"),
    ("train_adapter", "test_train_adapter", "        optimizer.zero_grad()\n", ""),
    ("train_adapter", "test_train_adapter", "weight_decay=0.0", "weight_decay=0.1"),
    ("train_adapter", "test_train_adapter", "    g = t.Generator().manual_seed(seed)\n", "    g = t.Generator().manual_seed(seed)\n    model.requires_grad_(True)\n"),
    ("train_adapter", "test_train_adapter", "if probe is not None and step % probe_every == 0:", "if probe is not None and step % probe_every == 1:"),
    ("dora_recompose_weight", "test_dora_recompose_weight", "direction / direction.norm(dim=-1, keepdim=True).clamp_min(eps) * magnitude[:, None]", "direction * magnitude[:, None]"),
    ("dora_recompose_weight", "test_dora_recompose_weight", "direction.norm(dim=-1, keepdim=True).clamp_min(eps)", "w0.norm(dim=-1, keepdim=True).clamp_min(eps)"),
    ("DoRALinear", "test_dora_linear", "return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)", "return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)"),
    ("DoRALinear", "test_dora_linear", "base.weight.detach().norm(dim=-1).clone()", "t.ones(base.out_features, device=base.weight.device)"),
    ("magnitude_direction_change", "test_magnitude_direction_change", ".abs().mean()", ".mean()"),
    ("magnitude_direction_change", "test_magnitude_direction_change", "(1 - F.cosine_similarity(w, w0, dim=-1)).mean()", "F.cosine_similarity(w, w0, dim=-1).mean()"),
    ("update_spectrum", "test_update_spectrum_and_effective_rank", "t.linalg.svdvals(delta.double().cpu())", "t.linalg.svdvals(delta.double().cpu()).flip(0)"),
    ("effective_rank", "test_update_spectrum_and_effective_rank", "p = s.square() / s.square().sum()", "p = s / s.sum()"),
    ("effective_rank", "test_update_spectrum_and_effective_rank", "t.special.xlogy(p, p).sum()", "(p * p.log()).sum()"),
    ("subspace_overlap", "test_subspace_overlap", "min(u1.shape[1], u2.shape[1])", "max(u1.shape[1], u2.shape[1])"),
    ("subspace_overlap", "test_subspace_overlap", "(u1.T @ u2).square().sum()", "(u1.T @ u2).abs().sum()"),
    ("intruder_dimensions", "test_intruder_dimensions", "[0][:, :k]", "[0][:, -k:]"),
    ("intruder_dimensions", "test_intruder_dimensions", "(best_match < tau)", "(best_match > tau)"),
    ("intruder_dimensions", "test_intruder_dimensions", "u = t.linalg.svd(w.double().cpu())[0][:, :k]", "u = t.linalg.svd(w0.double().cpu())[0][:, :k]"),
    ("random_update_like", "test_random_update_like", "    return update * (delta.norm() / update.norm())", "    return update"),
    ("random_update_like", "test_random_update_like", "t.randn(out, rank, generator=generator, dtype=delta.dtype) @ t.randn(rank, inn, generator=generator, dtype=delta.dtype)", "t.randn(out, inn, generator=generator, dtype=delta.dtype)"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"
