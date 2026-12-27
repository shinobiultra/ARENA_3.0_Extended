"""Tests for [15.3] QLoRA from Scratch.

Each `test_*` takes your implementation as its argument. The expected values come from bitsandbytes itself, from
brute force, or from hand-worked arithmetic, never from the lesson's own solutions.
"""

from __future__ import annotations

import math
from collections import Counter
from types import SimpleNamespace
from typing import Any, Callable

import bitsandbytes as bnb
import bitsandbytes.functional as bnb_functional
import torch as t
from torch import nn

from .utils import MARKERS, PromptExample


def _nf4_linear(in_features: int = 64, out_features: int = 12, *, bias: bool = True, seed: int = 0,
                compute_dtype: t.dtype = t.float32) -> bnb.nn.Linear4bit:
    t.manual_seed(seed)
    dense = nn.Linear(in_features, out_features, bias=bias)
    layer = bnb.nn.Linear4bit(
        in_features, out_features, bias=bias, compute_dtype=compute_dtype, compress_statistics=True, quant_type="nf4"
    )
    layer.load_state_dict(dense.state_dict())
    return layer.to("cpu")


def _brute_force_nf4(values: t.Tensor, block_size: int) -> t.Tensor:
    """Nearest NF4 code per value, scaled by its block's absmax, one value at a time."""
    codebook = bnb_functional.get_4bit_type("nf4", device="cpu").tolist()
    flat = values.detach().float().flatten().tolist()
    out = []
    for start in range(0, len(flat), block_size):
        block = flat[start : start + block_size]
        scale = max(abs(v) for v in block)
        for v in block:
            normalized = 0.0 if scale == 0 else v / scale
            out.append(min(codebook, key=lambda c: abs(normalized - c)) * scale)
    return t.tensor(out).reshape(values.shape)


# ---------------------------------------------------------------------------------------------------------------------
# 1️⃣ NF4 and the real storage
# ---------------------------------------------------------------------------------------------------------------------


def test_nf4_codebook(nf4_codebook: Callable[..., t.Tensor]) -> None:
    actual = nf4_codebook()
    expected = bnb_functional.get_4bit_type("nf4", device="cpu")
    assert actual.shape == (16,), f"expected 16 values, got shape {tuple(actual.shape)}"
    assert t.equal(actual, expected), "your NF4 values differ from bitsandbytes' (they must match exactly, in order)"
    print("All tests in `test_nf4_codebook` passed!")


def test_blockwise_absmax(blockwise_absmax: Callable[..., t.Tensor]) -> None:
    assert t.equal(blockwise_absmax(t.tensor([-1.0, 2.0, -3.0, 0.5, 7.0]), block_size=4), t.tensor([3.0, 7.0])), (
        "blocks of 4 over 5 values: the last block is padded with zeros, and the absmax uses absolute values"
    )
    assert t.equal(blockwise_absmax(t.tensor([[0.5, -0.25], [0.0, 0.0]]), block_size=2), t.tensor([0.5, 0.0]))
    print("All tests in `test_blockwise_absmax` passed!")


def test_quantize_dequantize_nf4(quantize_nf4: Callable[..., Any], dequantize_nf4: Callable[..., t.Tensor]) -> None:
    values = t.linspace(-2, 2, 64) + 0.01 * t.sin(t.arange(64))
    packed, state = bnb_functional.quantize_4bit(values, blocksize=64, compress_statistics=False, quant_type="nf4")
    expected = bnb_functional.dequantize_4bit(packed, state).reshape_as(values)
    actual = dequantize_nf4(quantize_nf4(values, block_size=64))
    assert t.equal(actual, expected), (
        f"your reconstruction differs from bitsandbytes' by up to {(actual - expected).abs().max():.3g}; it must be equal"
    )
    original = t.tensor([[-1.0, -0.31, 0.18], [0.74, 0.0, -0.05]])
    copy = original.clone()
    quantized = quantize_nf4(original, block_size=4)
    assert quantized.indices.dtype == t.uint8, "store the code indices as uint8"
    t.testing.assert_close(dequantize_nf4(quantized), _brute_force_nf4(original, 4))
    assert t.equal(original, copy), "quantize_nf4 must not modify its input"
    zeros = t.zeros(3, 5)
    assert t.equal(dequantize_nf4(quantize_nf4(zeros, block_size=4)), zeros), "an all-zero block must stay zero"
    print("All tests in `test_quantize_dequantize_nf4` passed!")


def test_quantization_error(quantization_error: Callable[..., dict[str, float]]) -> None:
    reference = t.tensor([1.0, -2.0, 0.5, 0.0])
    reconstructed = t.tensor([1.0, -1.5, 0.5, 0.25])
    metrics = quantization_error(reference, reconstructed)
    mse = (0.25 + 0.0625) / 4
    assert math.isclose(metrics["mse"], mse, rel_tol=1e-6)
    assert math.isclose(metrics["max_abs_error"], 0.5, rel_tol=1e-6)
    cosine = (1 + 3 + 0.25) / (math.sqrt(1 + 4 + 0.25) * math.sqrt(1 + 2.25 + 0.25 + 0.0625))
    assert math.isclose(metrics["cosine_similarity"], cosine, rel_tol=1e-5)
    assert math.isclose(metrics["sqnr_db"], 10 * math.log10((5.25 / 4) / mse), rel_tol=1e-5), (
        "SQNR is 10 log10(mean signal^2 / mean error^2)"
    )
    zero = t.zeros_like(reference)
    for a, b in [(reference, zero), (zero, reference)]:
        assert quantization_error(a, b)["cosine_similarity"] == 0, "use 0 when just one tensor is all zeros"
    assert quantization_error(zero, zero)["cosine_similarity"] == 1, "two all-zero tensors match exactly"
    tiny = 1e-10 * reference
    assert math.isclose(quantization_error(tiny, -tiny)["cosine_similarity"], -1.0, abs_tol=1e-6), (
        "even very short nonzero vectors point in opposite directions if one is the negative of the other"
    )
    print("All tests in `test_quantization_error` passed!")


def test_expected_dynamic_codebook(expected_dynamic_codebook: Callable[..., t.Tensor]) -> None:
    actual = expected_dynamic_codebook()
    layer = _nf4_linear()
    assert t.equal(actual, layer.weight.quant_state.state2.code), "must equal the map bitsandbytes stores in state2.code"
    print("All tests in `test_expected_dynamic_codebook` passed!")


def test_double_quantization(quantize: Callable[..., Any], dequantize: Callable[..., t.Tensor]) -> None:
    scales = t.tensor([0.2, 0.7, 1.2, 0.35, 0.9, 0.1, 0.55, 0.4])
    quantized = quantize(scales, block_size=4)
    assert quantized.codes.dtype == t.int8, "store the scale codes as int8"
    assert math.isclose(float(quantized.offset), float(scales.mean()), rel_tol=1e-6), "subtract the mean of the scales"
    centred = scales - scales.mean()
    expected_absmax = centred.view(2, 4).abs().amax(1)
    t.testing.assert_close(quantized.second_absmax, expected_absmax)
    expected_codes = t.round(127 * centred.view(2, 4) / expected_absmax[:, None]).to(t.int8)
    assert t.equal(quantized.codes.view(2, 4), expected_codes)
    reconstructed = dequantize(quantized)
    assert reconstructed.shape == scales.shape
    assert (scales - reconstructed).abs().max() < 0.003
    print("All tests in `test_double_quantization` passed!")


def test_nf4_storage_accounting(account: Callable[..., dict[str, Any]]) -> None:
    big = account(numel=1_048_576)
    assert big["paper_single_bits_per_weight"] == 4.5
    assert math.isclose(big["paper_double_bits_per_weight"], 4 + 8 / 64 + 32 / (64 * 256))
    assert big["single_bytes"] == 524_288 + 4 * 16_384
    assert big["double_bytes"] == 524_288 + 16_384 + 4 * 64 + 4
    small = account(numel=4097)
    assert small["packed_bytes"] == 2049 and small["blocks"] == 65 and small["groups"] == 1, (
        "round up: ceil(numel / 2) packed bytes, ceil(numel / 64) blocks, ceil(blocks / 256) groups"
    )
    assert small["double_bytes"] == 2049 + 65 + 4 + 4
    assert small["double_bits_per_weight"] > small["paper_double_bits_per_weight"]
    print("All tests in `test_nf4_storage_accounting` passed!")


def test_linear4bit_storage(account: Callable[[nn.Module], dict[str, Any]]) -> None:
    layer = _nf4_linear(66, 7)
    report = account(layer)
    assert report["original_numel"] == 462
    assert report["packed_weight_bytes"] == 231, "two 4-bit values per byte"
    assert report["packed_weight_dtype"] == "torch.uint8"
    assert report["quant_state_tensors"]["quant_state.code"]["shape"] == [16]
    assert report["quant_state_tensors"]["quant_state.state2.code"]["shape"] == [256]
    expected = 231 + layer.bias.untyped_storage().nbytes() + sum(
        tensor.untyped_storage().nbytes()
        for tensor in (layer.weight.quant_state.absmax, layer.weight.quant_state.code, layer.weight.quant_state.offset,
                       layer.weight.quant_state.state2.absmax, layer.weight.quant_state.state2.code)
    )
    assert report["actual_bytes"] == expected, f"expected {expected} bytes including both codebooks and the bias"
    assert report["actual_bytes"] > report["formula_double_bytes"]
    print("All tests in `test_linear4bit_storage` passed!")


def test_audit_linear4bit(audit: Callable[..., dict[str, Any]]) -> None:
    report = audit(_nf4_linear(), expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
    assert report["nf4_codebook_exact"] and report["dynamic_codebook_exact"]
    corruptions = {
        "NF4 codebook value nudged": lambda s: s.code.__setitem__(3, s.code[3] + 0.125),
        "dynamic codebook value nudged": lambda s: s.state2.code.__setitem__(17, s.state2.code[17] + 0.125),
        "NaN offset": lambda s: s.offset.fill_(float("nan")),
        "Inf nested absmax": lambda s: s.state2.absmax.fill_(float("inf")),
    }
    for description, corrupt in corruptions.items():
        layer = _nf4_linear()
        corrupt(layer.weight.quant_state)
        try:
            audit(layer, expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
        except RuntimeError:
            continue
        raise AssertionError(f"the audit accepted a layer with a {description}")
    try:
        audit(_nf4_linear(), expected_compute_dtype=t.bfloat16, expected_storage_dtype=t.uint8)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit accepted the wrong compute dtype")
    unnested = bnb.nn.Linear4bit(64, 8, compute_dtype=t.float32, compress_statistics=False, quant_type="nf4")
    unnested.load_state_dict(nn.Linear(64, 8).state_dict())
    try:
        audit(unnested.to("cpu"), expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit accepted a layer without double quantization")
    print("All tests in `test_audit_linear4bit` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# 2️⃣ Adapters on a 4-bit base
# ---------------------------------------------------------------------------------------------------------------------


def test_ste_nf4(ste_nf4: Callable[..., t.Tensor]) -> None:
    weight = t.tensor([[0.2, -0.4], [0.7, -1.0]], requires_grad=True)
    output = ste_nf4(weight, block_size=2)
    t.testing.assert_close(output.detach(), _brute_force_nf4(weight, 2))
    output.sum().backward()
    assert t.equal(weight.grad, t.ones_like(weight)), "the backward pass must treat the quantizer as the identity"
    print("All tests in `test_ste_nf4` passed!")


def test_toy_qlora_forward(fn: Callable[..., t.Tensor]) -> None:
    base = t.tensor([[0.4, 1.0], [0.0, -1.0]])
    a = t.tensor([[0.3, -0.2], [0.4, 0.1]], requires_grad=True)
    b = t.tensor([[0.1, -0.4], [0.2, 0.05]], requires_grad=True)
    inputs = t.tensor([[1.0, -2.0], [-0.5, 0.25]], requires_grad=True)
    weights = t.tensor([[0.7, -0.2], [0.1, 0.3]])
    scale = 5.0 / 2
    codebook = bnb_functional.get_4bit_type("nf4", device="cpu")
    quantized = t.tensor([[codebook[12], 1.0], [0.0, -1.0]])  # 0.4 / 1.0 rounds to NF4 entry 12
    expected = inputs.detach() @ quantized.T + scale * inputs.detach() @ a.detach().T @ b.detach().T
    output = fn(inputs, base, a, b, alpha=5.0, block_size=2)
    t.testing.assert_close(output, expected, msg="forward: x Q(W)^T + (alpha / r) x A^T B^T")
    (output * weights).sum().backward()
    t.testing.assert_close(a.grad, scale * b.detach().T @ weights.T @ inputs.detach())
    t.testing.assert_close(b.grad, scale * weights.T @ inputs.detach() @ a.detach().T)
    t.testing.assert_close(inputs.grad, weights @ quantized + scale * weights @ b.detach() @ a.detach())
    print("All tests in `test_toy_qlora_forward` passed!")


def test_qlora_linear(cls: type) -> None:
    t.manual_seed(0)
    base = _nf4_linear()
    wrapper = cls(base, rank=4, alpha=10.0)
    inputs = t.randn(5, 64)
    assert t.equal(wrapper(inputs), base(inputs)), "with B = 0 the wrapper must reproduce its base exactly"
    assert not wrapper.base.weight.requires_grad, "the 4-bit base must be frozen"
    assert wrapper.lora_a.dtype == wrapper.lora_b.dtype == t.float32
    assert wrapper.lora_a.shape == (4, 64) and wrapper.lora_b.shape == (12, 4)
    packed_before = base.weight.detach().clone()
    with t.no_grad():
        wrapper.lora_a.copy_(t.linspace(-0.2, 0.3, 4 * 64).reshape(4, 64))
        wrapper.lora_b.copy_(t.linspace(-0.1, 0.2, 12 * 4).reshape(12, 4))
    delta = 2.5 * wrapper.lora_b.detach() @ wrapper.lora_a.detach()
    t.testing.assert_close(wrapper.delta_weight(), delta, msg="delta_weight is (alpha / r) B A")
    actual = wrapper(inputs)
    t.testing.assert_close(actual, base(inputs).detach() + inputs @ delta.T, rtol=1e-5, atol=1e-6)
    actual.sum().backward()
    gradient = t.ones(5, 12)
    t.testing.assert_close(wrapper.lora_a.grad, 2.5 * wrapper.lora_b.detach().T @ gradient.T @ inputs)
    t.testing.assert_close(wrapper.lora_b.grad, 2.5 * gradient.T @ inputs @ wrapper.lora_a.detach().T)
    assert base.weight.grad is None and base.bias.grad is None, "the base received a gradient"
    assert t.equal(base.weight, packed_before), "the packed base changed"
    for bad, description in (
        (nn.Linear(8, 8), "a dense nn.Linear"),
        (bnb.nn.Linear4bit(64, 8, quant_type="nf4", compute_dtype=t.float32, compress_statistics=True), "an unmaterialized layer"),
    ):
        try:
            cls(bad, rank=2, alpha=2.0)
        except TypeError:
            continue
        raise AssertionError(f"QLoRALinear accepted {description}; raise TypeError")
    print("All tests in `test_qlora_linear` passed!")


def test_dequantize_bnb_weight(dequantize: Callable[[nn.Module], t.Tensor]) -> None:
    layer = _nf4_linear()
    expected = bnb_functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)
    assert t.equal(dequantize(layer), expected)
    inputs = t.randn(7, 64)
    assert t.equal(layer(inputs), inputs @ dequantize(layer).T + layer.bias), "on the CPU in fp32 the two paths agree exactly"
    print("All tests in `test_dequantize_bnb_weight` passed!")


def test_inject_qlora(inject: Callable[..., dict[str, nn.Module]], wrapper_cls: type) -> None:
    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _nf4_linear(64, 64, bias=False)
            self.v_proj = _nf4_linear(64, 64, bias=False, seed=1)
            self.norm = nn.LayerNorm(64)

    model = Attention()
    inserted = inject(model, ["q_proj"], rank=2, alpha=2.0)
    assert isinstance(model.q_proj, wrapper_cls) and list(inserted) == ["q_proj"]
    assert isinstance(model.v_proj, bnb.nn.Linear4bit), "only the named layer is wrapped"
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {"q_proj.lora_a", "q_proj.lora_b"}, f"only the adapter should be trainable, got {sorted(trainable)}"
    print("All tests in `test_inject_qlora` passed!")


def _assert_crossed(examples: list[PromptExample], name: str) -> None:
    subjects = {e.subject for e in examples}
    templates = {e.template_id for e in examples}
    counts = Counter((e.subject, e.template_id, e.label) for e in examples)
    assert set(counts.values()) == {1}, f"{name}: some (subject, template, label) appears more than once"
    assert set(counts) == {(s, tid, y) for s in subjects for tid in templates for y in (0, 1)}, f"{name}: not a complete cross"
    for e in examples:
        assert e.marker == MARKERS[e.label] and e.marker in e.prompt and e.subject in e.prompt, f"{name}: bad prompt {e}"


def test_codebook_data(make_examples, make_unseen, make_controls, audit) -> None:
    train, transfer = make_examples()
    unseen = make_unseen()
    assert (len(train), len(transfer), len(unseen)) == (60, 40, 40)
    for split, name in ((train, "train"), (transfer, "template transfer"), (unseen, "unseen subjects")):
        _assert_crossed(split, name)
        report = audit(split)
        assert report["complete_cross"] and report["subjects_balanced"] and report["templates_balanced"]
    assert {e.subject for e in unseen}.isdisjoint({e.subject for e in train}), "unseen subjects must be new"
    assert {e.subject for e in transfer} == {e.subject for e in train}
    templates = [{e.template_id for e in split} for split in (train, transfer, unseen)]
    assert all(templates[i].isdisjoint(templates[j]) for i in range(3) for j in range(i + 1, 3)), "templates must not repeat"
    lopsided = train[:-1]
    assert not audit(lopsided)["complete_cross"], "the audit accepted an incomplete cross"
    controls = make_controls(transfer)
    assert set(controls) == {"marker_swap", "marker_removed"}
    for source, swapped, removed in zip(transfer, controls["marker_swap"], controls["marker_removed"], strict=True):
        assert swapped.subject == removed.subject == source.subject
        assert swapped.template_id == removed.template_id == source.template_id
        assert swapped.label == 1 - source.label and swapped.marker == MARKERS[swapped.label] and swapped.marker in swapped.prompt
        assert removed.label == source.label and all(marker not in removed.prompt for marker in MARKERS)
    print("All tests in `test_codebook_data` passed!")


def test_name_only_baseline(make_examples, make_unseen, baseline) -> None:
    train, transfer = make_examples()
    assert baseline(train, transfer)["accuracy"] == 0.5
    assert baseline(train, make_unseen())["accuracy"] == 0.5
    skewed = [PromptExample("p", 1, "Alice", "x"), PromptExample("p", 1, "Alice", "y"), PromptExample("p", 0, "Ben", "x")]
    evaluation = [PromptExample("q", 1, "Alice", "z"), PromptExample("q", 0, "Ben", "z"), PromptExample("q", 1, "Zed", "z")]
    assert baseline(skewed, evaluation)["predictions"] == [1, 0, 1], (
        "predict each subject's majority training label, and the global majority for an unseen subject"
    )
    print("All tests in `test_name_only_baseline` passed!")


def test_randomize_training_labels(make_examples, randomize) -> None:
    train, _ = make_examples()
    shuffled = randomize(train, seed=7)
    assert [e.prompt for e in shuffled] == [e.prompt for e in train], "keep every prompt in place"
    assert sum(e.label for e in shuffled) == sum(e.label for e in train), "permute the labels, don't resample them"
    assert any(a.label != b.label for a, b in zip(train, shuffled, strict=True))
    assert [e.label for e in randomize(train, seed=7)] == [e.label for e in shuffled], "use the seed"
    print("All tests in `test_randomize_training_labels` passed!")


def test_train_on_codebook(fn: Callable[..., Any]) -> None:
    """Two steps on a tiny model, against two Adam steps worked out by hand."""

    class TinyTokenizer:
        eos_token = "<eos>"

        def encode(self, text: str, **_: Any) -> list[int]:
            return [{" red": 0, " blue": 1, " girl": 2, " sky": 3, " friend": 2, " happy": 3}[text]]

        def __call__(self, prompts: list[str], **_: Any) -> dict[str, t.Tensor]:
            rows = [0 if p == "A" else 1 if p == "B" else 3 if p.startswith("Tom") else 2 for p in prompts]
            ids = t.tensor(rows)[:, None]
            return {"input_ids": ids, "attention_mask": t.ones_like(ids)}

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logit_table = nn.Parameter(t.tensor([
                [0.4, -0.2, 0.1, 0.3], [-0.1, 0.7, 0.2, -0.4], [0.3, -0.5, 0.8, -0.1], [0.9, 0.2, -0.3, 0.6],
            ]))
            self.frozen_bias = nn.Parameter(t.tensor([0.2, -0.1, 0.1, -0.2]), requires_grad=False)

        def forward(self, input_ids: t.Tensor, **_: Any) -> Any:
            return SimpleNamespace(logits=self.logit_table[input_ids] + self.frozen_bias)

    model = TinyModel()
    expected = model.logit_table.detach().clone()
    bias = model.frozen_bias.detach().clone()
    generator = t.Generator().manual_seed(17)
    m1, m2 = t.zeros_like(expected), t.zeros_like(expected)
    expected_losses = []
    for step in (1, 2):
        rows = t.randint(2, (3,), generator=generator)
        targets = 1 - rows  # prompt "A" is labelled blue (1), "B" red (0)
        logits = expected[rows, :2] + bias[:2]
        loss = -(logits.log_softmax(-1)[t.arange(3), targets]).mean()
        gradient = t.zeros_like(expected)
        dlogits = logits.softmax(-1)
        dlogits[t.arange(3), targets] -= 1
        for row, delta in zip(rows, dlogits, strict=True):
            gradient[row, :2] += delta / 3
        replay_rows, replay_targets = t.tensor([2, 2, 3, 2]), t.tensor([2, 3, 2, 3])
        replay_logits = expected[replay_rows] + bias
        loss += 0.37 * -(replay_logits.log_softmax(-1)[t.arange(4), replay_targets]).mean()
        replay_gradient = replay_logits.softmax(-1)
        replay_gradient[t.arange(4), replay_targets] -= 1
        for row, delta in zip(replay_rows, replay_gradient, strict=True):
            gradient[row] += 0.37 * delta / 4
        gradient *= min(1.0, 1.0 / (float(gradient.norm()) + 1e-6))
        m1 = 0.9 * m1 + 0.1 * gradient
        m2 = 0.999 * m2 + 0.001 * gradient.square()
        expected -= 0.03 * (m1 / (1 - 0.9**step)) / ((m2 / (1 - 0.999**step)).sqrt() + 1e-8)
        expected_losses.append(float(loss))
    examples = [PromptExample("A", 1, "a", "oracle"), PromptExample("B", 0, "b", "oracle")]
    trace = fn(model, TinyTokenizer(), examples, steps=2, learning_rate=0.03, batch_size=3, seed=17, replay_weight=0.37)
    t.testing.assert_close(t.tensor(trace.losses), t.tensor(expected_losses), msg="losses differ from the hand-worked steps")
    t.testing.assert_close(model.logit_table, expected, rtol=1e-5, atol=2e-7, msg="parameters differ after two Adam steps")
    assert t.equal(model.frozen_bias, bias) and model.frozen_bias.grad is None, "a frozen parameter changed"
    assert (trace.steps, trace.examples_seen) == (2, 6)
    assert (trace.trainable_parameter_count, trace.trainable_parameter_bytes) == (16, 64)
    assert trace.optimizer_state_bytes == 132 and trace.optimizer_state_dtypes == {"torch.float32": 33}, (
        "AdamW keeps two fp32 moments per trainable value plus a step counter"
    )
    print("All tests in `test_train_on_codebook` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# 3️⃣ The measured comparison
# ---------------------------------------------------------------------------------------------------------------------


def test_audit_nf4_model(audit: Callable[..., dict[str, Any]]) -> None:
    class TinyQuantizedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = _nf4_linear(64, 8)
            self.v_proj = _nf4_linear(64, 8, seed=1)
            self.extra = _nf4_linear(64, 8, seed=2)

    model = TinyQuantizedModel()
    report = audit(model, ("q_proj", "v_proj"), expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
    assert report["intended_module_count"] == 2 and report["materialized_module_count"] == 3
    assert report["unexpected_linear4bit_modules"] == ["extra"]
    model.v_proj = nn.Linear(64, 8)
    try:
        audit(model, ("q_proj", "v_proj"), expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit accepted a model whose intended layer stayed dense")
    model.v_proj = _nf4_linear(64, 8)
    model.v_proj.weight.quant_state.code[0] -= 0.5
    try:
        audit(model, ("q_proj", "v_proj"), expected_compute_dtype=t.float32, expected_storage_dtype=t.uint8)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the audit accepted a layer with a corrupt codebook: audit every layer, not just the first")
    print("All tests in `test_audit_nf4_model` passed!")


def test_resident_training_state(fn: Callable[..., dict[str, int]]) -> None:
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.unembed = nn.Linear(4, 10, bias=False)
            self.unembed.weight = self.embed.weight  # tied: one storage, two names
            self.proj = _nf4_linear(64, 8, bias=False)
            self.register_buffer("mask", t.ones(16, 16, dtype=t.bool))

    model = Tiny()
    model.embed.weight.grad = t.zeros_like(model.embed.weight)
    state = fn(model, optimizer_state_bytes=96)
    quant = model.proj.weight.quant_state
    assert state["parameters"] == 10 * 4 * 4 + 256, (
        f"parameters: the tied embedding once (160 bytes) plus the packed 4-bit weight (256 bytes), got {state['parameters']}"
    )
    expected_quant = sum(x.untyped_storage().nbytes() for x in (quant.absmax, quant.code, quant.offset, quant.state2.absmax, quant.state2.code))
    assert state["quant_state"] == expected_quant, f"quant_state: expected {expected_quant} bytes, got {state['quant_state']}"
    assert state["buffers"] == 256, f"buffers: a 16 x 16 bool mask is 256 bytes, got {state['buffers']}"
    assert state["gradients"] == 160 and state["optimizer_state"] == 96
    assert state["total"] == 160 + 256 + expected_quant + 256 + 160 + 96
    print("All tests in `test_resident_training_state` passed!")


def test_summarize_spectrum(fn: Callable[[t.Tensor], Any]) -> None:
    low = fn(t.tensor([[1.0, 2.0], [2.0, 4.0]]))
    assert low.effective_rank < 1.01 and low.numerical_rank == 1 and math.isclose(low.stable_rank, 1.0, rel_tol=1e-5)
    full = fn(t.eye(3))
    assert math.isclose(full.effective_rank, 3.0, rel_tol=1e-5) and full.numerical_rank == 3
    assert math.isclose(full.stable_rank, 3.0, rel_tol=1e-5) and math.isclose(full.top_singular_value_fraction, 1 / 3, rel_tol=1e-5)
    two = fn(t.diag(t.tensor([3.0, 1.0])))
    p = t.tensor([0.75, 0.25])
    assert math.isclose(two.effective_rank, float((-(p * p.log()).sum()).exp()), rel_tol=1e-5), (
        "effective rank: exp of the entropy of the singular values normalized to sum to 1"
    )
    assert math.isclose(two.stable_rank, 10 / 9, rel_tol=1e-5), "stable rank: ||W||_F^2 / sigma_1^2"
    assert math.isclose(two.update_norm, math.sqrt(10), rel_tol=1e-5)
    zero = fn(t.zeros(3, 2))
    assert zero.effective_rank == zero.stable_rank == zero.numerical_rank == 0
    print("All tests in `test_summarize_spectrum` passed!")


def test_quantization_stress_test(fn: Callable[..., dict[str, Any]]) -> None:
    stress = fn(seed=0)
    assert set(stress) == {"clean", "outlier"} and set(stress["clean"]) == {"8", "32", "64", "128"}
    small, large = stress["outlier"]["8"]["non_outlier_mse"], stress["outlier"]["128"]["non_outlier_mse"]
    assert large > 10 * small, "with an outlier, a block of 128 should damage its neighbours far more than a block of 8"
    assert stress["clean"]["128"]["non_outlier_mse"] < large
    assert "sqnr_db" in stress["clean"]["8"]
    print("All tests in `test_quantization_stress_test` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# 4️⃣ Comparing fused and dense projections
# ---------------------------------------------------------------------------------------------------------------------


def _bf16_samples() -> t.Tensor:
    values = t.tensor([1.0, 1.5, 1.9921875, 2.0, 3.0, 4.0, 5.0, 7.96875, 8.0, 0.0078125, 0.3, 100.0, 1e-30, 6e4])
    return t.cat([values, -values, t.randn(200, generator=t.Generator().manual_seed(0)) * 10]).to(t.bfloat16)


def test_bf16_ulp(fn: Callable[[t.Tensor], t.Tensor]) -> None:
    x = _bf16_samples()
    up = t.nextafter(x.abs(), t.tensor(float("inf"), dtype=t.bfloat16))
    expected = up.double() - x.abs().double()
    actual = fn(x)
    assert actual.dtype == t.float64, "return float64"
    t.testing.assert_close(actual, expected, rtol=0, atol=0, msg="bf16_ulp(x) must equal nextafter(|x|, +inf) - |x|")
    zero = fn(t.zeros(1, dtype=t.bfloat16))
    smallest = t.nextafter(t.zeros(1, dtype=t.bfloat16), t.ones(1, dtype=t.bfloat16)).double()
    assert t.equal(zero, smallest), f"the spacing at 0 is the smallest subnormal bf16, {float(smallest[0]):.3g}"
    assert float(fn(t.tensor([5.0], dtype=t.float64))[0]) == 2**-5, "works for float64 input too: ulp(5) = 2^-5"
    print("All tests in `test_bf16_ulp` passed!")


def test_ulp_distance(fn: Callable[[t.Tensor, t.Tensor], t.Tensor]) -> None:
    x = _bf16_samples()
    x = x[x != 0]
    inf = t.tensor(float("inf"), dtype=t.bfloat16)
    for direction in (inf, -inf):
        neighbour = t.nextafter(x, direction)
        assert t.equal(fn(x, neighbour), t.ones_like(x, dtype=t.float64)), "neighbouring bf16 values are 1 ULP apart"
        assert t.equal(fn(neighbour, x), t.ones_like(x, dtype=t.float64)), "the distance is symmetric"
    assert t.equal(fn(x, x), t.zeros_like(x, dtype=t.float64))
    two = t.nextafter(t.nextafter(t.tensor([5.0], dtype=t.bfloat16), inf), inf)
    assert float(fn(t.tensor([5.0], dtype=t.bfloat16), two)[0]) == 2.0
    assert float(fn(t.tensor([5.0], dtype=t.float64), t.tensor([5.0 + 2**-6], dtype=t.float64))[0]) == 0.5
    print("All tests in `test_ulp_distance` passed!")


def test_parity_report(fn: Callable[..., dict[str, Any]], make_nf4_linear: Callable[..., nn.Module]) -> None:
    layer = make_nf4_linear(64, 16, bias=False, seed=3)
    layer.compute_dtype = t.bfloat16
    inputs = t.randn(4, 64, generator=t.Generator().manual_seed(0)).to(t.bfloat16)
    weight = bnb_functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).to(t.bfloat16)
    dense = t.nn.functional.linear(inputs, weight)
    reference = t.nn.functional.linear(inputs.double(), weight.double())
    row, col = divmod(int(dense.float().abs().argmax()), dense.shape[1])
    # Step towards the fp64 value, so one planted ULP stays within 1 ULP of it and two don't.
    towards = t.tensor(float("inf") if reference[row, col] >= dense[row, col].double() else float("-inf"), dtype=t.bfloat16)

    for steps in (0, 1, 2):
        planted = dense.clone()
        for _ in range(steps):
            planted[row, col] = t.nextafter(planted[row, col], towards)
        layer.forward = lambda x, planted=planted: planted
        report = fn(layer, inputs)
        assert math.isclose(report["max_ulp_between"], steps), (
            f"planted a {steps}-ULP disagreement, but max_ulp_between = {report['max_ulp_between']}"
        )
        expected_abs = float((planted.double() - dense.double()).abs().max())
        assert math.isclose(report["max_abs_diff"], expected_abs), "max_abs_diff is the largest |fused - dense|"
        if steps:
            assert math.isclose(report["output_at_max"], float(dense[row, col].double().abs())), (
                "output_at_max is |dense| where the largest difference is"
            )
        assert 0 < report["max_ulp_dense_vs_fp64"] <= 0.5 + 1e-9, (
            "the dense bf16 result should be within half a ULP of an fp64 reference of the same operands, and not "
            f"exactly equal to it everywhere; got {report['max_ulp_dense_vs_fp64']}"
        )
        assert report["within_1_ulp"] == (steps <= 1), f"{steps} planted ULPs: within_1_ulp should be {steps <= 1}"
        assert report["old_check_passes"] == (expected_abs <= 0.01)

    # Zero inputs isolate the bias. At 1.5 a bf16 ULP is 2**-7, and the fp64 reference is exact.
    biased = make_nf4_linear(64, 16, bias=True, seed=3)
    biased.compute_dtype = t.bfloat16
    biased.bias = nn.Parameter(t.full((16,), 1.5, dtype=t.bfloat16), requires_grad=False)
    zeros = t.zeros(2, 64, dtype=t.bfloat16)
    planted = t.full((2, 16), 1.5, dtype=t.bfloat16)
    planted[0, 0] += 2**-7
    biased.forward = lambda x: planted
    report = fn(biased, zeros)
    assert report["output_at_max"] == 1.5 and report["max_abs_diff"] == 2**-7, (
        "with zero inputs the dense result must equal the bias"
    )
    assert report["max_ulp_dense_vs_fp64"] == 0 and report["max_ulp_fused_vs_fp64"] == 1, (
        "include the same bias in the fp64 reference as in the dense and fused paths"
    )
    assert report["max_ulp_between"] == 1 and report["within_1_ulp"] and report["old_check_passes"]
    print("All tests in `test_parity_report` passed!")
