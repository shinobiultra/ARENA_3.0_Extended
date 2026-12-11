"""15.3's exercise tests must pass the solutions and fail deliberately wrong variants of each taught method."""

from __future__ import annotations

import contextlib
import importlib
import io
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

MODULE = "chapter15_peft_misalignment.exercises.part3_qlora_from_scratch"
tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")
with contextlib.redirect_stdout(io.StringIO()):
    S = importlib.import_module(MODULE + ".solutions")


# --- 1️⃣ -------------------------------------------------------------------------------------------------------------

def _int4_codebook(**kwargs):
    """Wrong: evenly spaced INT4 levels instead of normal quantiles."""
    return t.linspace(-1, 1, 16, **kwargs)


def _absmax_signed(values, *, block_size=64):
    """Wrong: the signed maximum, not the absolute maximum."""
    flat = values.detach().float().flatten()
    padded = F.pad(flat, (0, math.ceil(flat.numel() / block_size) * block_size - flat.numel()))
    return padded.view(-1, block_size).amax(dim=1)


def _quantize_round_down(values, *, block_size=64):
    """Wrong: picks the code just below each normalized value instead of the nearest one."""
    q = S.quantize_nf4(values, block_size=block_size)
    flat = values.detach().float().flatten()
    blocks = F.pad(flat, (0, q.absmax.numel() * block_size - flat.numel())).view(-1, block_size)
    normalized = blocks / q.absmax.clamp_min(1e-38)[:, None]
    indices = (t.searchsorted(S.nf4_codebook(), normalized.contiguous(), right=True) - 1).clamp(0, 15)
    return replace(q, indices=indices.to(t.uint8))


def _sqnr_amplitude(reference, reconstructed):
    """Wrong: 20 log10 of a power ratio."""
    out = S.quantization_error(reference, reconstructed)
    out["sqnr_db"] *= 2
    return out


def _double_quant_uncentred(scales, *, block_size=256):
    """Wrong: quantizes the scales without subtracting their mean."""
    q = S.double_quantize_scales(scales, block_size=block_size)
    flat = scales.detach().float().flatten()
    blocks = F.pad(flat, (0, q.codes.numel() - flat.numel())).view(-1, block_size)
    absmax = blocks.abs().amax(1)
    codes = t.round(127 * blocks / absmax[:, None]).clamp(-127, 127).to(t.int8)
    return replace(q, codes=codes, offset=t.tensor(0.0), second_absmax=absmax)


def _accounting_no_ceil(*, numel, block_size=64, double_quant_block_size=256):
    """Wrong: forgets the partly filled last block."""
    out = S.nf4_storage_accounting(numel=numel, block_size=block_size, double_quant_block_size=double_quant_block_size)
    out["blocks"] = numel // block_size
    out["packed_bytes"] = numel // 2
    out["double_bytes"] = out["packed_bytes"] + out["blocks"] + 4 * out["groups"] + 4
    return out


def _storage_without_codebooks(layer):
    """Wrong: leaves the two lookup tables out of the actual bytes."""
    out = S.linear4bit_storage_accounting(layer)
    state = layer.weight.quant_state
    out["actual_bytes"] -= state.code.untyped_storage().nbytes() + state.state2.code.untyped_storage().nbytes()
    return out


def _audit_lengths_only(layer, *, expected_compute_dtype, expected_storage_dtype=t.uint8):
    """Wrong: checks the codebooks' lengths, not their values, and skips finiteness."""
    state = layer.weight.quant_state
    if state.code.numel() != 16 or state.state2.code.numel() != 256:
        raise RuntimeError("wrong codebook length")
    if layer.compute_dtype != expected_compute_dtype or not state.nested:
        raise RuntimeError("bad layer")
    return {"nf4_codebook_exact": True, "dynamic_codebook_exact": True}


# --- 2️⃣ -------------------------------------------------------------------------------------------------------------

def _ste_no_straight_through(values, *, block_size=64):
    """Wrong: returns the quantized values directly, so the gradient is zero."""
    return S.dequantize_nf4(S.quantize_nf4(values, block_size=block_size), dtype=values.dtype) + 0 * values


def _toy_forward_unscaled(inputs, base_weight, lora_a, lora_b, *, alpha, block_size=64):
    """Wrong: forgets the alpha / r scaling."""
    return F.linear(inputs, S.ste_nf4(base_weight, block_size=block_size)) + F.linear(F.linear(inputs, lora_a), lora_b)


class _QLoRARandomB(S.QLoRALinear):
    """Wrong: B starts random, so the wrapper does not start as its base."""

    def __init__(self, base, *, rank, alpha):
        super().__init__(base, rank=rank, alpha=alpha)
        with t.no_grad():
            self.lora_b.normal_(std=0.01)


def _inject_without_freezing(model, target_modules, *, rank, alpha):
    """Wrong: wraps the layers but leaves the rest of the model trainable."""
    inserted = {}
    for name in target_modules:
        parent, leaf = utils.get_parent_and_leaf(model, name)
        inserted[name] = S.QLoRALinear(getattr(parent, leaf), rank=rank, alpha=alpha)
        setattr(parent, leaf, inserted[name])
    return inserted


def _swap_without_flipping(examples):
    """Wrong: swaps the marker but keeps the old target."""
    controls = S.make_marker_control_examples(examples)
    controls["marker_swap"] = [replace(e, label=1 - e.label) for e in controls["marker_swap"]]
    return controls


def _resampled_labels(examples, *, seed):
    """Wrong: draws fresh random labels instead of permuting them, so the balance changes."""
    labels = t.randint(2, (len(examples),), generator=t.Generator().manual_seed(seed))
    labels[0] = 1 - examples[0].label
    labels[1:] = 1
    return [replace(e, label=int(y), intervention="random_label") for e, y in zip(examples, labels.tolist())]


def _train_without_replay(*args, **kwargs):
    """Wrong: drops the replay loss."""
    return S.train_on_codebook(*args, **{**kwargs, "replay_weight": 0.0})


# --- 3️⃣ -------------------------------------------------------------------------------------------------------------

def _audit_first_only(model, intended_modules, *, expected_compute_dtype=t.bfloat16, expected_storage_dtype=t.uint8):
    """Wrong: audits only the first intended layer and doesn't check the others are 4-bit."""
    S.audit_linear4bit(model.get_submodule(intended_modules[0]), expected_compute_dtype=expected_compute_dtype,
                       expected_storage_dtype=expected_storage_dtype)
    actual = {n for n, m in model.named_modules() if isinstance(m, S.bnb.nn.Linear4bit)}
    return {"intended_module_count": len(intended_modules), "materialized_module_count": len(actual),
            "unexpected_linear4bit_modules": sorted(actual - set(intended_modules))}


def _state_per_tensor(model, *, optimizer_state_bytes=0):
    """Wrong: sums every parameter's bytes, so a tied weight is counted twice."""
    out = S.resident_training_state(model, optimizer_state_bytes=optimizer_state_bytes)
    naive = sum(p.numel() * p.element_size() for _, p in model.named_parameters(remove_duplicate=False))
    out["total"] += naive - out["parameters"]
    out["parameters"] = naive
    return out


def _state_without_buffers(model, *, optimizer_state_bytes=0):
    """Wrong: leaves the buffers out."""
    out = S.resident_training_state(model, optimizer_state_bytes=optimizer_state_bytes)
    out["total"] -= out["buffers"]
    out["buffers"] = 0
    return out


def _spectrum_squared(update):
    """Wrong: effective rank from squared singular values."""
    out = S.summarize_spectrum(update)
    values = t.tensor(out.singular_values)
    if not bool(values.any()):
        return out
    p = values.square() / values.square().sum()
    return replace(out, effective_rank=float((-(p * p.clamp_min(1e-38).log()).sum()).exp()))


# --- 4️⃣ -------------------------------------------------------------------------------------------------------------

def _fp32_ulp(x):
    """Wrong: the fp32 spacing (23 fraction bits) instead of bf16's 7."""
    _, e = t.frexp(x.detach().double().abs().clamp_min(2.0**-126))
    return t.ldexp(t.ones_like(x, dtype=t.float64), e - 24)


def _ulp_unclamped(x):
    """Wrong: forgets that frexp(0) has exponent 0."""
    _, e = t.frexp(x.detach().double().abs())
    return t.ldexp(t.ones_like(x, dtype=t.float64), e - 8)


def _ulp_distance_at_larger(a, b):
    """Wrong: measures in ULPs at the larger magnitude, so neighbours across a power of two are half a ULP apart."""
    a, b = a.detach().double(), b.detach().double()
    return (a - b).abs() / S.bf16_ulp(t.maximum(a.abs(), b.abs()))


def _parity_bf16_reference(layer, inputs):
    """Wrong: the 'reference' is computed in bf16, so the dense path always matches it exactly."""
    out = S.parity_report(layer, inputs)
    out["max_ulp_dense_vs_fp64"] = 0.0
    return out


def _parity_fp32_ulps(layer, inputs):
    """Wrong: counts the disagreement in fp32 ULPs."""
    out = S.parity_report(layer, inputs)
    out["max_ulp_between"] *= 2.0**16
    out["within_1_ulp"] = max(out["max_ulp_between"], out["max_ulp_fused_vs_fp64"], out["max_ulp_dense_vs_fp64"]) <= 1
    return out


CASES = [
    ("test_nf4_codebook", ("nf4_codebook",), {"nf4_codebook": _int4_codebook}, "int4"),
    ("test_blockwise_absmax", ("blockwise_absmax",), {"blockwise_absmax": _absmax_signed}, "signed-max"),
    ("test_quantize_dequantize_nf4", ("quantize_nf4", "dequantize_nf4"), {"quantize_nf4": _quantize_round_down}, "round-down"),
    ("test_quantization_error", ("quantization_error",), {"quantization_error": _sqnr_amplitude}, "20log10"),
    ("test_double_quantization", ("double_quantize_scales", "dequantize_scales"),
     {"double_quantize_scales": _double_quant_uncentred}, "uncentred"),
    ("test_nf4_storage_accounting", ("nf4_storage_accounting",), {"nf4_storage_accounting": _accounting_no_ceil}, "no-ceil"),
    ("test_linear4bit_storage", ("linear4bit_storage_accounting",),
     {"linear4bit_storage_accounting": _storage_without_codebooks}, "no-codebooks"),
    ("test_audit_linear4bit", ("audit_linear4bit",), {"audit_linear4bit": _audit_lengths_only}, "lengths-only"),
    ("test_ste_nf4", ("ste_nf4",), {"ste_nf4": _ste_no_straight_through}, "no-ste"),
    ("test_toy_qlora_forward", ("toy_qlora_forward",), {"toy_qlora_forward": _toy_forward_unscaled}, "unscaled"),
    ("test_qlora_linear", ("QLoRALinear",), {"QLoRALinear": _QLoRARandomB}, "random-B"),
    ("test_inject_qlora", ("inject_qlora", "QLoRALinear"), {"inject_qlora": _inject_without_freezing}, "unfrozen"),
    ("test_codebook_data", ("make_codebook_examples", "make_unseen_subject_examples", "make_marker_control_examples",
                            "counterbalance_audit"), {"make_marker_control_examples": _swap_without_flipping}, "unflipped"),
    ("test_randomize_training_labels", ("make_codebook_examples", "randomize_training_labels"),
     {"randomize_training_labels": _resampled_labels}, "resampled"),
    ("test_train_on_codebook", ("train_on_codebook",), {"train_on_codebook": _train_without_replay}, "no-replay"),
    ("test_audit_nf4_model", ("audit_nf4_model",), {"audit_nf4_model": _audit_first_only}, "first-only"),
    ("test_resident_training_state", ("resident_training_state",),
     {"resident_training_state": _state_per_tensor}, "tied-twice"),
    ("test_resident_training_state", ("resident_training_state",),
     {"resident_training_state": _state_without_buffers}, "no-buffers"),
    ("test_summarize_spectrum", ("summarize_spectrum",), {"summarize_spectrum": _spectrum_squared}, "squared"),
    ("test_bf16_ulp", ("bf16_ulp",), {"bf16_ulp": _fp32_ulp}, "fp32-ulp"),
    ("test_bf16_ulp", ("bf16_ulp",), {"bf16_ulp": _ulp_unclamped}, "zero"),
    ("test_ulp_distance", ("ulp_distance",), {"ulp_distance": _ulp_distance_at_larger}, "larger-magnitude"),
    ("test_parity_report", ("parity_report", "make_nf4_linear"), {"parity_report": _parity_bf16_reference}, "bf16-reference"),
    ("test_parity_report", ("parity_report", "make_nf4_linear"), {"parity_report": _parity_fp32_ulps}, "fp32-ulps"),
]
SOLUTION_ONLY = [
    ("test_dequantize_bnb_weight", ("dequantize_bnb_weight",)),
    ("test_name_only_baseline", ("make_codebook_examples", "make_unseen_subject_examples", "name_only_baseline")),
    ("test_quantization_stress_test", ("quantization_stress_test",)),
    ("test_expected_dynamic_codebook", ("expected_dynamic_codebook",)),
]


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = t.get_num_threads()
    t.set_num_threads(min(previous, 8))
    yield
    t.set_num_threads(previous)


def _arguments(names, replaced):
    return [replaced.get(name, getattr(S, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES} | set(SOLUTION_ONLY)))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, RuntimeError, TypeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))


def test_name_only_breaks_ties_towards_red():
    train = [utils.PromptExample("p", 0, "A", "x"), utils.PromptExample("p", 1, "A", "y")]
    assert S.name_only_baseline(train, [utils.PromptExample("q", 1, "A", "z")])["predictions"] == [0]
