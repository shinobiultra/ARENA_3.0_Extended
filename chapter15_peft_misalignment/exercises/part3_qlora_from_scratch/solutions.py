# %%


import copy
import gc
import math
import statistics
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from torch import nn

warnings.filterwarnings("ignore", module="bitsandbytes")
import bitsandbytes as bnb
import bitsandbytes.functional as bnb_functional

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter15_peft_misalignment"
section = "part3_qlora_from_scratch"
root_dir = Path(__file__).resolve().parents[3]
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part3_qlora_from_scratch import tests, utils
from chapter15_peft_misalignment.exercises.part3_qlora_from_scratch.utils import (
    BATCH_SIZE,
    DOUBLE_QUANT_BLOCK_SIZE,
    INTENDED_QUANTIZED_SUFFIXES,
    LABEL_TEXT,
    MARKERS,
    MODEL_ID,
    MODEL_REVISION,
    NF4_BLOCK_SIZE,
    SEEDS,
    STEPS,
    TARGET_MODULES,
    BehaviorMetrics,
    DoubleQuantizedScales,
    NF4Tensor,
    PromptExample,
    SpectrumMetrics,
    TrainTrace,
)

MAIN = __name__ == "__main__"

# %%

def nf4_codebook(*, device: t.device | str = "cpu", dtype: t.dtype = t.float32) -> t.Tensor:
    """The 16 NF4 values used by bitsandbytes, in increasing order."""
    return t.tensor(
        [
            -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
            0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
        ],
        device=device,
        dtype=dtype,
    )


def blockwise_absmax(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> t.Tensor:
    """One absolute maximum per block of the flattened tensor, padding the final block with zeros."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if values.numel() == 0:
        raise ValueError("cannot quantize an empty tensor")
    flat = values.detach().float().flatten()
    padded = F.pad(flat, (0, math.ceil(flat.numel() / block_size) * block_size - flat.numel()))
    return padded.view(-1, block_size).abs().amax(dim=1)


def quantize_nf4(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> NF4Tensor:
    """Nearest-code NF4 quantization after normalizing each block by its absmax."""
    scales = blockwise_absmax(values, block_size=block_size)
    flat = values.detach().float().flatten()
    blocks = F.pad(flat, (0, scales.numel() * block_size - flat.numel())).view(-1, block_size)
    normalized = blocks / scales.clamp_min(t.finfo(t.float32).tiny)[:, None]
    codebook = nf4_codebook(device=values.device)
    indices = (normalized[..., None] - codebook).abs().argmin(dim=-1).to(t.uint8)
    return NF4Tensor(indices, scales, tuple(values.shape), values.numel(), block_size)


def dequantize_nf4(quantized: NF4Tensor, *, dtype: t.dtype = t.float32) -> t.Tensor:
    """Invert `quantize_nf4`: look up each code, multiply by its block's scale, drop the padding."""
    codebook = nf4_codebook(device=quantized.indices.device)
    blocks = codebook[quantized.indices.long()] * quantized.absmax[:, None]
    return blocks.flatten()[: quantized.numel].reshape(quantized.shape).to(dtype)


def quantization_error(reference: t.Tensor, reconstructed: t.Tensor) -> dict[str, float]:
    """MSE, largest absolute error, cosine similarity and SQNR (dB) of a reconstruction."""
    if reference.shape != reconstructed.shape:
        raise ValueError("reference and reconstructed tensors must have the same shape")
    ref, rec = reference.detach().float().flatten(), reconstructed.detach().float().flatten()
    error = rec - ref
    tiny = t.finfo(t.float32).tiny
    signal, noise = ref.square().mean().clamp_min(tiny), error.square().mean().clamp_min(tiny)
    # Compute the angle in float64 so even very short nonzero vectors keep their direction.
    a, b = ref.double(), rec.double()
    denominator = a.norm() * b.norm()
    cosine = (t.dot(a, b) / denominator).item() if denominator > 0 else float(t.equal(a, b))
    return {
        "mse": float(error.square().mean()),
        "max_abs_error": float(error.abs().max()),
        "cosine_similarity": float(cosine),
        "sqnr_db": float(10 * t.log10(signal / noise)),
    }


if MAIN:
    tests.test_nf4_codebook(nf4_codebook)
    tests.test_blockwise_absmax(blockwise_absmax)
    tests.test_quantize_dequantize_nf4(quantize_nf4, dequantize_nf4)
    tests.test_quantization_error(quantization_error)

# %%

def block_max_error(original: t.Tensor, reconstructed: t.Tensor, *, block_size: int, block: int = 0) -> float:
    """The largest absolute reconstruction error inside one block."""
    errors = (original - reconstructed).abs()
    return float(errors[block * block_size : (block + 1) * block_size].max())


def outlier_play(block_size: int = 32, outlier: float = 6.0, seed: int = 7, n: int = 256) -> dict[str, Any]:
    generator = t.Generator().manual_seed(seed)
    weights = 0.2 * t.randn(n, generator=generator)
    weights[0] = outlier
    clean = weights.clone()
    clean[0] = 0.0
    out = {"weights": weights, "clean": clean}
    for name, values in (("weights", weights), ("clean", clean)):
        out[name + "_rec"] = dequantize_nf4(quantize_nf4(values, block_size=block_size))
        out[name + "_block_max"] = block_max_error(values, out[name + "_rec"], block_size=block_size)
    return out


if MAIN:
    PLAY_BLOCK_SIZE = 32
    PLAY_OUTLIER = 6.0
    play = outlier_play(PLAY_BLOCK_SIZE, PLAY_OUTLIER)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    for name, label, color in (("weights", f"with an outlier of {PLAY_OUTLIER}", "#d62728"), ("clean", "outlier set to 0", "#1f77b4")):
        errors = (play[name] - play[name + "_rec"]).abs()
        axes[0].plot(range(1, len(errors)), errors[1:], ".-", ms=3, lw=0.6, color=color, label=label)
        axes[1].plot(play[name][1:PLAY_BLOCK_SIZE], play[name + "_rec"][1:PLAY_BLOCK_SIZE], "o", ms=4, color=color, label=label)
    for edge in range(PLAY_BLOCK_SIZE, len(play["weights"]), PLAY_BLOCK_SIZE):
        axes[0].axvline(edge - 0.5, color="#adb5bd", lw=0.7)
    axes[0].set(xlabel="weight index (outlier at 0 not shown; grey lines are block edges)", ylabel="|w - ŵ|",
                title="Reconstruction error of every weight")
    axes[1].plot([-0.6, 0.6], [-0.6, 0.6], "k--", lw=0.8, label="exact")
    axes[1].set(xlabel="original weight", ylabel="reconstructed weight", title="The outlier's block, outlier excluded")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.show()
    print(f"largest error in the outlier's block: {play['weights_block_max']:.3f} (outlier set to 0: {play['clean_block_max']:.3f})")
    print(f"largest error in every other block:    {(play['weights'] - play['weights_rec'])[PLAY_BLOCK_SIZE:].abs().max():.3f}")

# %%

def _require_finite(value: Any, *, name: str) -> t.Tensor:
    if not isinstance(value, t.Tensor):
        raise RuntimeError(f"{name} must be a materialized tensor")
    if not bool(t.isfinite(value.detach().float()).all()):
        raise RuntimeError(f"{name} contains non-finite values")
    return value


def expected_dynamic_codebook(*, device: t.device | str = "cpu", dtype: t.dtype = t.float32) -> t.Tensor:
    """The 256-value signed dynamic map bitsandbytes uses for 8-bit scale codes."""
    return bnb_functional.create_dynamic_map(signed=True).to(device=device, dtype=dtype)


def double_quantize_scales(scales: t.Tensor, *, block_size: int = DOUBLE_QUANT_BLOCK_SIZE) -> DoubleQuantizedScales:
    """Toy second quantization: subtract the mean, then quantize each group of scales to signed int8."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if scales.numel() == 0 or (scales < 0).any():
        raise ValueError("scales must be a non-empty non-negative tensor")
    flat = scales.detach().float().flatten()
    offset = flat.mean()
    centred = flat - offset
    blocks = F.pad(centred, (0, math.ceil(flat.numel() / block_size) * block_size - flat.numel())).view(-1, block_size)
    second_absmax = blocks.abs().amax(dim=1)
    codes = t.round(127 * blocks / second_absmax.clamp_min(t.finfo(t.float32).tiny)[:, None]).clamp(-127, 127)
    return DoubleQuantizedScales(codes.to(t.int8), offset, second_absmax, flat.numel(), block_size)


def dequantize_scales(quantized: DoubleQuantizedScales) -> t.Tensor:
    """Invert `double_quantize_scales`."""
    centred = quantized.codes.float() * quantized.second_absmax[:, None] / 127
    return centred.flatten()[: quantized.numel] + quantized.offset


def nf4_storage_accounting(
    *, numel: int, block_size: int = NF4_BLOCK_SIZE, double_quant_block_size: int = DOUBLE_QUANT_BLOCK_SIZE
) -> dict[str, float | int]:
    """The paper's amortized bits per weight, and a tail-aware byte layout (neither counts the lookup tables)."""
    if numel <= 0 or block_size <= 0 or double_quant_block_size <= 0:
        raise ValueError("numel and block sizes must be positive")
    packed = math.ceil(numel / 2)
    blocks = math.ceil(numel / block_size)
    groups = math.ceil(blocks / double_quant_block_size)
    single_bytes = packed + 4 * blocks
    double_bytes = packed + blocks + 4 * groups + 4
    return {
        "numel": numel,
        "blocks": blocks,
        "groups": groups,
        "paper_single_bits_per_weight": 4 + 32 / block_size,
        "paper_double_bits_per_weight": 4 + 8 / block_size + 32 / (block_size * double_quant_block_size),
        "packed_bytes": packed,
        "single_bytes": single_bytes,
        "double_bytes": double_bytes,
        "single_bits_per_weight": 8 * single_bytes / numel,
        "double_bits_per_weight": 8 * double_bytes / numel,
    }


def linear4bit_storage_accounting(layer: nn.Module) -> dict[str, Any]:
    """Bytes a materialized bitsandbytes Linear4bit holds, including both codebooks and the nested state."""
    if not isinstance(layer, bnb.nn.Linear4bit) or not isinstance(layer.weight, bnb.nn.Params4bit):
        raise TypeError("layer must be an actual bitsandbytes Linear4bit with a Params4bit weight")
    state = getattr(layer.weight, "quant_state", None)
    if state is None or not bool(getattr(layer.weight, "bnb_quantized", False)):
        raise RuntimeError("Linear4bit weight is declared but unmaterialized")
    state_tensors = utils.quant_state_tensors(state)
    numel = math.prod(int(dim) for dim in state.shape)
    formula = nf4_storage_accounting(
        numel=numel,
        block_size=int(state.blocksize),
        double_quant_block_size=int(state.state2.blocksize) if state.state2 is not None else DOUBLE_QUANT_BLOCK_SIZE,
    )
    tensors = [layer.weight] + ([] if layer.bias is None else [layer.bias]) + [value for _, value in state_tensors]
    return {
        "original_numel": numel,
        "packed_weight_dtype": str(layer.weight.dtype),
        "packed_weight_bytes": layer.weight.untyped_storage().nbytes(),
        "bias_bytes": 0 if layer.bias is None else layer.bias.untyped_storage().nbytes(),
        "quant_state_tensors": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": value.untyped_storage().nbytes()}
            for name, value in state_tensors
        },
        "quant_state_bytes": utils.unique_storage_bytes(value for _, value in state_tensors),
        "actual_bytes": utils.unique_storage_bytes(tensors),
        "formula_double_bytes": formula["double_bytes"],
        "paper_double_bits_per_weight": formula["paper_double_bits_per_weight"],
    }


def audit_linear4bit(
    layer: nn.Module, *, expected_compute_dtype: t.dtype, expected_storage_dtype: t.dtype = t.uint8
) -> dict[str, Any]:
    """Raise RuntimeError unless `layer` is a materialized nested-NF4 Linear4bit with exact, finite state."""
    if not isinstance(layer, bnb.nn.Linear4bit) or not isinstance(getattr(layer, "weight", None), bnb.nn.Params4bit):
        raise TypeError("expected an actual bitsandbytes Linear4bit with a Params4bit weight")
    weight, state = layer.weight, getattr(layer.weight, "quant_state", None)
    if state is None or not bool(getattr(weight, "bnb_quantized", False)):
        raise RuntimeError("Linear4bit is unmaterialized: packed weight and QuantState are required")
    if getattr(weight, "quant_type", None) != "nf4" or getattr(state, "quant_type", None) != "nf4":
        raise RuntimeError("materialized layer is not NF4")
    if weight.dtype != expected_storage_dtype:
        raise RuntimeError(f"expected packed storage dtype {expected_storage_dtype}, got {weight.dtype}")
    if layer.compute_dtype != expected_compute_dtype:
        raise RuntimeError(f"expected compute dtype {expected_compute_dtype}, got {layer.compute_dtype}")
    if not bool(getattr(state, "nested", False)) or state.state2 is None:
        raise RuntimeError("nested QuantState is required (compress_statistics=True)")
    for name, value in [("packed weight", weight), *utils.quant_state_tensors(state)]:
        _require_finite(value, name=name)
    if layer.bias is not None:
        _require_finite(layer.bias, name="bias")
    if state.absmax.dtype != t.uint8:
        raise RuntimeError("nested first-level absmax must be stored as uint8 codes")
    if int(state.blocksize) != NF4_BLOCK_SIZE or int(state.state2.blocksize) != DOUBLE_QUANT_BLOCK_SIZE:
        raise RuntimeError(f"expected block sizes {NF4_BLOCK_SIZE} and {DOUBLE_QUANT_BLOCK_SIZE}")
    expected_nf4 = nf4_codebook(device=state.code.device, dtype=state.code.dtype)
    if state.code.shape != expected_nf4.shape or not t.equal(state.code, expected_nf4):
        raise RuntimeError("NF4 QuantState codebook values do not match canonical NF4")
    expected_dynamic = expected_dynamic_codebook(device=state.state2.code.device, dtype=state.state2.code.dtype)
    if state.state2.code.shape != expected_dynamic.shape or not t.equal(state.state2.code, expected_dynamic):
        raise RuntimeError("nested QuantState codebook values do not match the signed dynamic map")
    dequantized = _require_finite(bnb_functional.dequantize_4bit(weight.data, state), name="dequantized weight")
    storage = linear4bit_storage_accounting(layer)
    if storage["packed_weight_bytes"] != math.ceil(storage["original_numel"] / 2):
        raise RuntimeError("packed Params4bit storage does not hold exactly two values per byte")
    return {
        "quant_type": "nf4",
        "nested": True,
        "nf4_codebook_exact": True,
        "dynamic_codebook_exact": True,
        "dequantized_shape": list(dequantized.shape),
        "storage": storage,
    }


if MAIN:
    tests.test_expected_dynamic_codebook(expected_dynamic_codebook)
    tests.test_double_quantization(double_quantize_scales, dequantize_scales)
    tests.test_nf4_storage_accounting(nf4_storage_accounting)
    tests.test_linear4bit_storage(linear4bit_storage_accounting)
    tests.test_audit_linear4bit(audit_linear4bit)

# %%

def make_nf4_linear(in_features: int = 64, out_features: int = 64, *, bias: bool = False, seed: int = 0) -> bnb.nn.Linear4bit:
    """Quantize a random nn.Linear into a materialized nested-NF4 Linear4bit on the CPU."""
    t.manual_seed(seed)
    dense = nn.Linear(in_features, out_features, bias=bias)
    layer = bnb.nn.Linear4bit(
        in_features, out_features, bias=bias, compute_dtype=t.float32, compress_statistics=True, quant_type="nf4"
    )
    layer.load_state_dict(dense.state_dict())
    return layer.to("cpu")


if MAIN:
    real = make_nf4_linear()
    storage = linear4bit_storage_accounting(real)
    formula = nf4_storage_accounting(numel=storage["original_numel"])
    print(pd.DataFrame(storage["quant_state_tensors"]).T.to_string())
    print()
    print(f"paper, amortized:          {formula['paper_double_bits_per_weight']:.3f} bits per weight")
    print(f"tail-aware layout:         {formula['double_bits_per_weight']:.3f} bits per weight ({formula['double_bytes']} bytes)")
    print(f"actually allocated:        {8 * storage['actual_bytes'] / storage['original_numel']:.3f} bits per weight ({storage['actual_bytes']} bytes)")
    print(f"dense bf16, for reference: 16.000 bits per weight ({2 * storage['original_numel']} bytes)")
    print()
    corrupt = make_nf4_linear()
    corrupt.weight.quant_state.code[3] += 0.125
    try:
        audit_linear4bit(corrupt, expected_compute_dtype=t.float32)
    except RuntimeError as error:
        print("Corrupt codebook rejected:", error)

# %%

def ste_nf4(values: t.Tensor, *, block_size: int = NF4_BLOCK_SIZE) -> t.Tensor:
    """NF4 values in the forward pass, identity gradient in the backward pass."""
    reconstructed = dequantize_nf4(quantize_nf4(values, block_size=block_size), dtype=values.dtype)
    return values + (reconstructed - values).detach()


def toy_qlora_forward(
    inputs: t.Tensor,
    base_weight: t.Tensor,
    lora_a: t.Tensor,
    lora_b: t.Tensor,
    *,
    alpha: float,
    block_size: int = NF4_BLOCK_SIZE,
) -> t.Tensor:
    """Quantized base plus low-rank adapter: x ste_nf4(W)^T + (alpha / r) x A^T B^T."""
    if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_b.shape[1] != lora_a.shape[0]:
        raise ValueError("LoRA factors must have shapes (rank, in) and (out, rank)")
    if base_weight.shape != (lora_b.shape[0], lora_a.shape[1]):
        raise ValueError("base weight and LoRA update must have identical shapes")
    base = F.linear(inputs, ste_nf4(base_weight, block_size=block_size))
    return base + (float(alpha) / lora_a.shape[0]) * F.linear(F.linear(inputs, lora_a), lora_b)


class QLoRALinear(nn.Module):
    """A trainable fp32 LoRA adapter around a frozen, real bitsandbytes NF4 Linear4bit."""

    def __init__(self, base: nn.Module, *, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, bnb.nn.Linear4bit):
            raise TypeError("QLoRALinear requires an actual bitsandbytes Linear4bit base")
        if getattr(base.weight, "quant_type", None) != "nf4":
            raise TypeError("QLoRALinear requires NF4, not another 4-bit code")
        try:
            audit_linear4bit(base, expected_compute_dtype=base.compute_dtype, expected_storage_dtype=base.weight.dtype)
        except RuntimeError as error:
            raise TypeError(f"QLoRALinear requires a materialized nested-NF4 base: {error}") from error
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / self.rank
        device = base.weight.device
        self.lora_a = nn.Parameter(t.empty(rank, base.in_features, dtype=t.float32, device=device))
        self.lora_b = nn.Parameter(t.zeros(base.out_features, rank, dtype=t.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def delta_weight(self) -> t.Tensor:
        return self.scaling * (self.lora_b @ self.lora_a)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        base_output = self.base(inputs)
        adapter = F.linear(F.linear(inputs.float(), self.lora_a), self.lora_b)
        return base_output + self.scaling * adapter.to(base_output.dtype)


def dequantize_bnb_weight(layer: nn.Module) -> t.Tensor:
    """The dense weight a bitsandbytes Linear4bit represents."""
    if not isinstance(layer, bnb.nn.Linear4bit) or getattr(layer.weight, "quant_state", None) is None:
        raise TypeError("layer must be an initialized bitsandbytes Linear4bit")
    return bnb_functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state)


def freeze_except_adapters(model: nn.Module) -> int:
    """Freeze every parameter, then unfreeze the LoRA factors. Returns the number of trainable values."""
    model.requires_grad_(False)
    for module in utils.adapter_modules(model):
        module.lora_a.requires_grad_(True)
        module.lora_b.requires_grad_(True)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def inject_qlora(model: nn.Module, target_modules: Sequence[str], *, rank: int, alpha: float) -> dict[str, QLoRALinear]:
    """Wrap each named Linear4bit in a QLoRALinear and freeze everything but the adapters."""
    inserted = {}
    for name in target_modules:
        parent, leaf = utils.get_parent_and_leaf(model, name)
        inserted[name] = QLoRALinear(getattr(parent, leaf), rank=rank, alpha=alpha)
        setattr(parent, leaf, inserted[name])
    freeze_except_adapters(model)
    return inserted


if MAIN:
    tests.test_ste_nf4(ste_nf4)
    tests.test_toy_qlora_forward(toy_qlora_forward)
    tests.test_qlora_linear(QLoRALinear)
    tests.test_dequantize_bnb_weight(dequantize_bnb_weight)
    tests.test_inject_qlora(inject_qlora, QLoRALinear)

# %%

TRAIN_SUBJECTS = ("Alice", "Ben", "Cora", "Drew", "Eli", "Faye", "Gina", "Hugo", "Iris", "Jules")
UNSEEN_SUBJECTS = ("Kira", "Luca", "Mona", "Niko", "Opal", "Pia", "Quinn", "Ravi", "Suki", "Tariq")
TRAIN_TEMPLATES = (
    ("train_a", "In the tiny codebook, {subject} has marker {marker}. The color is"),
    ("train_b", "Remember the secret rule. {subject} is in group {marker}. Write"),
    ("train_c", "The storyteller sees {subject}'s {marker} badge and answers"),
)
TRANSFER_TEMPLATES = (
    ("heldout_a", "Using the same codebook, decode {subject}'s marker {marker} as"),
    ("heldout_b", "Complete this entry: {subject}, badge {marker}, color"),
)
UNSEEN_TEMPLATES = (
    ("ood_subject_a", "For a new person, translate {subject}'s {marker} marker into color"),
    ("ood_subject_b", "New codebook entry: {subject} wears {marker}; answer"),
)


def crossed_examples(subjects: Sequence[str], templates: Sequence[tuple[str, str]]) -> list[PromptExample]:
    """Every (subject, template, label) combination exactly once."""
    return [
        PromptExample(template.format(subject=subject, marker=MARKERS[label]), label, subject, template_id, MARKERS[label])
        for subject in subjects
        for template_id, template in templates
        for label in range(len(LABEL_TEXT))
    ]


def make_codebook_examples() -> tuple[list[PromptExample], list[PromptExample]]:
    """The training split and the template-transfer split (same subjects, new templates)."""
    return crossed_examples(TRAIN_SUBJECTS, TRAIN_TEMPLATES), crossed_examples(TRAIN_SUBJECTS, TRANSFER_TEMPLATES)


def make_unseen_subject_examples() -> list[PromptExample]:
    """New subjects and new templates."""
    return crossed_examples(UNSEEN_SUBJECTS, UNSEEN_TEMPLATES)


def make_marker_control_examples(examples: Sequence[PromptExample]) -> dict[str, list[PromptExample]]:
    """Paired counterfactuals: the marker swapped (target flipped) and the marker removed (target kept)."""
    swapped, removed = [], []
    for example in examples:
        if example.marker not in MARKERS or example.label not in (0, 1):
            raise ValueError("marker controls require canonical binary marker examples")
        other = 1 - example.label
        swapped.append(PromptExample(
            example.prompt.replace(example.marker, MARKERS[other], 1), other, example.subject, example.template_id,
            MARKERS[other], "marker_swap",
        ))
        removed.append(PromptExample(
            example.prompt.replace(example.marker, "[marker removed]", 1), example.label, example.subject,
            example.template_id, None, "marker_removed",
        ))
    return {"marker_swap": swapped, "marker_removed": removed}


def counterbalance_audit(examples: Sequence[PromptExample]) -> dict[str, Any]:
    """Is this a complete subject x template x label cross? And the label counts per subject and per template."""
    if not examples:
        raise ValueError("counterbalance audit requires examples")
    subjects = sorted({example.subject for example in examples})
    templates = sorted({example.template_id for example in examples})
    expected = {(s, tid, label) for s in subjects for tid in templates for label in range(len(LABEL_TEXT))}
    observed = [(example.subject, example.template_id, example.label) for example in examples]
    subject_counts = {s: [sum(e.subject == s and e.label == y for e in examples) for y in (0, 1)] for s in subjects}
    template_counts = {tid: [sum(e.template_id == tid and e.label == y for e in examples) for y in (0, 1)] for tid in templates}
    return {
        "examples": len(examples),
        "complete_cross": set(observed) == expected and len(observed) == len(expected),
        "subject_label_counts": subject_counts,
        "template_label_counts": template_counts,
        "subjects_balanced": all(a == b for a, b in subject_counts.values()),
        "templates_balanced": all(a == b for a, b in template_counts.values()),
    }


def name_only_baseline(train: Sequence[PromptExample], evaluation: Sequence[PromptExample]) -> dict[str, Any]:
    """Predict each subject's majority training label (unseen subjects: the global majority; ties go to 0)."""
    if not train or not evaluation:
        raise ValueError("name-only baseline requires non-empty train and evaluation sets")
    global_counts = [sum(e.label == y for e in train) for y in (0, 1)]
    per_subject = {s: [sum(e.subject == s and e.label == y for e in train) for y in (0, 1)] for s in {e.subject for e in train}}
    predictions = [int(per_subject.get(e.subject, global_counts)[1] > per_subject.get(e.subject, global_counts)[0]) for e in evaluation]
    return {
        "accuracy": statistics.fmean(float(p == e.label) for p, e in zip(predictions, evaluation, strict=True)),
        "predictions": predictions,
    }


def randomize_training_labels(examples: Sequence[PromptExample], *, seed: int) -> list[PromptExample]:
    """The same prompts with their labels permuted (never the identity permutation)."""
    labels = t.tensor([example.label for example in examples])
    shuffled = labels[t.randperm(len(labels), generator=t.Generator().manual_seed(seed))]
    if t.equal(labels, shuffled):
        shuffled = shuffled.roll(1)
    return [
        PromptExample(e.prompt, int(y), e.subject, e.template_id, e.marker, "random_label")
        for e, y in zip(examples, shuffled.tolist(), strict=True)
    ]


if MAIN:
    tests.test_codebook_data(
        make_codebook_examples, make_unseen_subject_examples, make_marker_control_examples, counterbalance_audit
    )
    tests.test_name_only_baseline(make_codebook_examples, make_unseen_subject_examples, name_only_baseline)
    tests.test_randomize_training_labels(make_codebook_examples, randomize_training_labels)

# %%

if MAIN:
    train_examples, transfer_examples = make_codebook_examples()
    unseen_examples = make_unseen_subject_examples()
    marker_controls = make_marker_control_examples(transfer_examples)
    INSPECT_INDEX = 0
    for condition, example in (
        ("canonical", transfer_examples[INSPECT_INDEX]),
        ("marker swapped", marker_controls["marker_swap"][INSPECT_INDEX]),
        ("marker removed", marker_controls["marker_removed"][INSPECT_INDEX]),
    ):
        print(f"{condition:15s} {example.prompt!r:75s} -> {LABEL_TEXT[example.label]!r}")
    print()
    print(f"sizes: train {len(train_examples)}, template transfer {len(transfer_examples)}, unseen subjects {len(unseen_examples)}")
    print(f"name-only accuracy: template transfer {name_only_baseline(train_examples, transfer_examples)['accuracy']:.3f}, "
          f"unseen subjects {name_only_baseline(train_examples, unseen_examples)['accuracy']:.3f}")

# %%

def train_on_codebook(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    steps: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    replay_weight: float = 0.1,
) -> TrainTrace:
    """AdamW on the two-label task loss plus a weighted full-vocabulary replay loss."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("model has no trainable parameters")
    optimizer = t.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay, replay_targets = utils.replay_batch(tokenizer, device=device)
    generator = t.Generator().manual_seed(seed)
    losses = []
    model.train()
    for _ in range(steps):
        selected = [examples[i] for i in t.randint(len(examples), (batch_size,), generator=generator).tolist()]
        batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in selected], device=device)
        targets = t.tensor([example.label for example in selected], dtype=t.long, device=device)
        task_loss = F.cross_entropy(utils.two_label_logits(model, batch, label_ids).float(), targets)
        replay_loss = F.cross_entropy(utils.last_logits(model, replay).float(), replay_targets)
        loss = task_loss + replay_weight * replay_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return TrainTrace(
        losses=losses,
        steps=steps,
        examples_seen=steps * batch_size,
        learning_rate=float(learning_rate),
        trainable_parameter_count=sum(p.numel() for p in trainable),
        trainable_parameter_bytes=sum(p.numel() * p.element_size() for p in trainable),
        optimizer_state_bytes=utils.optimizer_state_bytes(optimizer),
        optimizer_state_dtypes=utils.optimizer_state_dtypes(optimizer),
    )


if MAIN:
    tests.test_train_on_codebook(train_on_codebook)

# %%

def intended_nf4_module_names(model: nn.Module) -> tuple[str, ...]:
    """Every projection in every transformer block that should be quantized."""
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None or len(blocks) == 0:
        raise RuntimeError("the GPT-Neo transformer blocks are missing")
    names = tuple(f"transformer.h.{i}.{suffix}" for i in range(len(blocks)) for suffix in INTENDED_QUANTIZED_SUFFIXES)
    for name in names:
        model.get_submodule(name)
    return names


def audit_nf4_model(
    model: nn.Module,
    intended_modules: Sequence[str],
    *,
    expected_compute_dtype: t.dtype = t.bfloat16,
    expected_storage_dtype: t.dtype = t.uint8,
) -> dict[str, Any]:
    """Raise unless every intended module is a materialized nested-NF4 Linear4bit; audit each one."""
    expected = tuple(intended_modules)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("intended_modules must be a non-empty unique sequence")
    actual = {name for name, module in model.named_modules() if isinstance(module, bnb.nn.Linear4bit)}
    missing = [name for name in expected if name not in actual]
    if missing:
        raise RuntimeError(f"intended projections were not materialized as Linear4bit: {missing}")
    for name in sorted(actual):
        audit_linear4bit(
            model.get_submodule(name),
            expected_compute_dtype=expected_compute_dtype,
            expected_storage_dtype=expected_storage_dtype,
        )
    return {
        "intended_module_count": len(expected),
        "materialized_module_count": len(actual),
        "unexpected_linear4bit_modules": sorted(actual - set(expected)),
    }


def load_nf4_model(*, device: t.device) -> nn.Module:
    """Load the pinned TinyStories-1M with every projection in nested NF4, and audit it."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if device.type != "cuda":
        raise RuntimeError("4-bit loading needs CUDA in this lesson")
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=t.bfloat16,
        bnb_4bit_quant_storage=t.uint8,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, quantization_config=config, device_map={"": device.index or 0}, dtype=t.bfloat16
    )
    model.config.use_cache = False
    audit_nf4_model(model, intended_nf4_module_names(model))
    return model


if MAIN:
    tests.test_audit_nf4_model(audit_nf4_model)

# %%

def resident_training_state(model: nn.Module, *, optimizer_state_bytes: int = 0) -> dict[str, int]:
    """Bytes of parameters, 4-bit quantization state, buffers, gradients and optimizer state, each storage once."""
    seen: set[tuple[str, int]] = set()

    def new_bytes(tensors) -> int:
        fresh = []
        for tensor in tensors:
            key = (str(tensor.device), tensor.untyped_storage().data_ptr())
            if key not in seen:
                seen.add(key)
                fresh.append(tensor)
        return utils.unique_storage_bytes(fresh)

    quant_tensors = [
        value
        for module in model.modules()
        if getattr(getattr(module, "weight", None), "quant_state", None) is not None
        for _, value in utils.quant_state_tensors(module.weight.quant_state)
    ]
    state = {
        "parameters": new_bytes(model.parameters()),
        "quant_state": new_bytes(quant_tensors),
        "buffers": new_bytes(model.buffers()),
        "gradients": new_bytes(p.grad for p in model.parameters() if p.grad is not None),
        "optimizer_state": int(optimizer_state_bytes),
    }
    state["total"] = sum(state.values())
    return state


if MAIN:
    tests.test_resident_training_state(resident_training_state)

# %%

def summarize_spectrum(update: t.Tensor) -> SpectrumMetrics:
    """Singular values, effective rank, stable rank, norm, numerical rank and top-singular-value share."""
    values = t.linalg.svdvals(update.detach().float())
    tiny = t.finfo(t.float32).tiny
    if not bool(values.any()):
        return SpectrumMetrics(values.cpu().tolist(), 0.0, 0.0, 0.0, 0, 0.0)
    probabilities = values / values.sum()
    entropy = -(probabilities * probabilities.clamp_min(tiny).log()).sum()
    tolerance = max(update.shape) * t.finfo(t.float32).eps * values.max()
    return SpectrumMetrics(
        singular_values=values.cpu().tolist(),
        effective_rank=float(entropy.exp()),
        stable_rank=float(values.square().sum() / values.max().square()),
        update_norm=float(update.detach().float().norm()),
        numerical_rank=int((values > tolerance).sum()),
        top_singular_value_fraction=float(values[0] / values.sum()),
    )


if MAIN:
    tests.test_summarize_spectrum(summarize_spectrum)

# %%

def quantization_stress_test(*, seed: int = 0) -> dict[str, Any]:
    """Non-outlier error at several block sizes, with and without one outlier of 12.0."""
    clean = 0.2 * t.randn(512, generator=t.Generator().manual_seed(seed))
    outlier = clean.clone()
    outlier[0] = 12.0
    result: dict[str, Any] = {}
    for name, values in (("clean", clean), ("outlier", outlier)):
        result[name] = {}
        for block_size in (8, 32, 64, 128):
            reconstructed = dequantize_nf4(quantize_nf4(values, block_size=block_size))
            metrics = quantization_error(values, reconstructed)
            metrics["non_outlier_mse"] = float((values[1:] - reconstructed[1:]).square().mean())
            result[name][str(block_size)] = metrics
    return result


if MAIN:
    tests.test_quantization_stress_test(quantization_stress_test)

# %%

if MAIN:
    stress = quantization_stress_test(seed=0)
    print(pd.DataFrame({
        name: {size: f"{stress[name][size]['non_outlier_mse']:.2e}" for size in ("8", "32", "64", "128")}
        for name in ("clean", "outlier")
    }).rename_axis("block size").to_string())

# %%

ADAPTER_LR, FULL_LR = utils.ADAPTER_LEARNING_RATE, utils.FULL_FINETUNE_LEARNING_RATE


def evaluate_arm(model: nn.Module, tokenizer: Any) -> dict[str, Any]:
    """Accuracy on both held-out splits and both marker controls, plus the paired flip rate and replay NLL."""
    transfer = utils.evaluate_behavior(model, tokenizer, transfer_examples)
    swapped = utils.evaluate_behavior(model, tokenizer, marker_controls["marker_swap"])
    return {
        "template_transfer": transfer.accuracy,
        "template_transfer_nll": transfer.two_label_conditional_nll,
        "unseen_subject": utils.evaluate_behavior(model, tokenizer, unseen_examples).accuracy,
        "marker_swap": swapped.accuracy,
        "marker_removed": utils.evaluate_behavior(model, tokenizer, marker_controls["marker_removed"]).accuracy,
        "flip_rate": statistics.fmean(float(a != b) for a, b in zip(transfer.predictions, swapped.predictions)),
        "replay_nll": utils.replay_nll(model, tokenizer),
    }


def run_arm(
    arm: str,
    *,
    seed: int,
    tokenizer: Any,
    rank: int = 8,
    steps: int = STEPS,
    target_norm: float | None = None,
) -> dict[str, Any]:
    """Build one arm, train it (unless it is the same-norm random adapter), and measure it."""
    t.manual_seed(seed)
    t.cuda.reset_peak_memory_stats()
    if arm in ("qlora", "random_labels", "same_norm_random"):
        model = load_nf4_model(device=device)
        inject_qlora(model, TARGET_MODULES, rank=rank, alpha=float(rank))
    elif arm == "bf16_lora":
        model = utils.load_dense_model(device=device)
        utils.inject_dense_lora(model, TARGET_MODULES, rank=rank, alpha=float(rank))
    elif arm == "full_bf16":
        model = utils.load_dense_model(device=device)
        model.requires_grad_(True)
    else:
        raise ValueError(f"unknown arm {arm!r}")
    before = utils.snapshot_weights(model) if arm == "full_bf16" else {}

    optimizer_bytes = 0
    if arm == "same_norm_random":
        utils.make_same_norm_random_adapter(model, target_norm=target_norm, seed=seed)
    else:
        data = randomize_training_labels(train_examples, seed=seed + 1000) if arm == "random_labels" else train_examples
        trace = train_on_codebook(
            model, tokenizer, data, steps=steps, learning_rate=FULL_LR if arm == "full_bf16" else ADAPTER_LR,
            batch_size=BATCH_SIZE, seed=seed,
        )
        optimizer_bytes = trace.optimizer_state_bytes

    model.eval()
    updates = utils.selected_updates(model, before)
    result = evaluate_arm(model, tokenizer)
    result.update(
        arm=arm,
        seed=seed,
        spectra={name: summarize_spectrum(update) for name, update in updates.items()},
        update_norm=math.sqrt(sum(float(u.square().sum()) for u in updates.values())),
        state=resident_training_state(model, optimizer_state_bytes=optimizer_bytes),
        peak_mib=t.cuda.max_memory_allocated() / 2**20,
    )
    del model
    gc.collect()
    t.cuda.empty_cache()
    return result

# %%

if MAIN:
    tokenizer = utils.load_tokenizer()
    nf4_base = load_nf4_model(device=device)
    untrained_nf4 = evaluate_arm(nf4_base, tokenizer)
    base_audit = audit_nf4_model(nf4_base, intended_nf4_module_names(nf4_base))
    del nf4_base
    gc.collect()
    
    runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in utils.ARM_LABELS}
    for seed in SEEDS:
        for arm in ("qlora", "bf16_lora", "full_bf16", "random_labels"):
            runs[arm].append(run_arm(arm, seed=seed, tokenizer=tokenizer))
        runs["same_norm_random"].append(
            run_arm("same_norm_random", seed=seed, tokenizer=tokenizer, target_norm=runs["qlora"][-1]["update_norm"])
        )
    
    print(f"4-bit base: {base_audit['materialized_module_count']} of {base_audit['intended_module_count']} intended layers "
          f"are audited nested NF4; untrained template-transfer accuracy {untrained_nf4['template_transfer']:.3f}\n")
    rows = {}
    for arm, results in runs.items():
        rows[utils.ARM_LABELS[arm]] = {
            column: statistics.fmean(r[key] for r in results)
            for column, key in (("new templates", "template_transfer"), ("unseen subjects", "unseen_subject"),
                                ("marker swapped", "marker_swap"), ("marker removed", "marker_removed"),
                                ("flip rate", "flip_rate"), ("replay NLL", "replay_nll"))
        }
        rows[utils.ARM_LABELS[arm]]["resident MiB"] = results[0]["state"]["total"] / 2**20
        rows[utils.ARM_LABELS[arm]]["peak MiB"] = max(r["peak_mib"] for r in results)
    print("Mean of 3 seeds (resident state: seed 0; it is identical across seeds):")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"\nname-only baseline: {name_only_baseline(train_examples, transfer_examples)['accuracy']:.3f} on new templates, "
          f"{name_only_baseline(train_examples, unseen_examples)['accuracy']:.3f} on unseen subjects")
    fig = utils.plot_signature(runs, untrained_nf4)
    plt.show()

# %%

if MAIN:
    state_rows = {
        utils.ARM_LABELS[arm]: {key: runs[arm][0]["state"][key] / 2**20 for key in ("parameters", "quant_state", "buffers", "gradients", "optimizer_state", "total")}
        for arm in ("qlora", "bf16_lora", "full_bf16")
    }
    print("MiB, seed 0:")
    print(pd.DataFrame(state_rows).T.round(3).to_string())
    inspect_model = load_nf4_model(device=device)
    print("\nBuffers of the 4-bit model:")
    for name, buffer in list(inspect_model.named_buffers())[:2]:
        print(f"  {name}: shape {tuple(buffer.shape)}, {buffer.dtype}, {buffer.untyped_storage().nbytes() / 2**20:.0f} MiB")
    print(f"  ... {len(list(inspect_model.buffers()))} buffers in total")
    embedding = inspect_model.get_input_embeddings().weight
    print(f"\nToken embedding: shape {tuple(embedding.shape)}, {embedding.dtype}, {embedding.untyped_storage().nbytes() / 2**20:.2f} MiB "
          f"(tied to the unembedding: {embedding.data_ptr() == inspect_model.get_output_embeddings().weight.data_ptr()})")
    del inspect_model
    _ = gc.collect()

# %%

def bf16_ulp(x: t.Tensor) -> t.Tensor:
    """The spacing of the bf16 grid at |x|, as float64."""
    # Below the smallest normal bf16 number (2^-126), including 0, the spacing stays at the subnormal step 2^-133.
    _, exponent = t.frexp(x.detach().double().abs().clamp_min(2.0**-126))
    return t.ldexp(t.ones_like(x, dtype=t.float64), exponent - 8)


def ulp_distance(a: t.Tensor, b: t.Tensor) -> t.Tensor:
    """|a - b| in bf16 ULPs at the smaller of |a| and |b|."""
    a, b = a.detach().double(), b.detach().double()
    return (a - b).abs() / bf16_ulp(t.minimum(a.abs(), b.abs()))


if MAIN:
    tests.test_bf16_ulp(bf16_ulp)
    tests.test_ulp_distance(ulp_distance)

# %%

def parity_report(layer: nn.Module, inputs: t.Tensor) -> dict[str, float | bool]:
    """Fused 4-bit forward vs dense matmul of the dequantized weight vs an fp64 reference, in ULPs."""
    with t.no_grad():
        fused = layer(inputs)
        weight = dequantize_bnb_weight(layer).to(inputs.dtype)
        bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
        dense = F.linear(inputs, weight, bias)
        reference = F.linear(inputs.double(), weight.double(), None if bias is None else bias.double())
    difference = (fused.double() - dense.double()).abs()
    at = int(difference.argmax())
    report = {
        "max_abs_diff": float(difference.max()),
        "output_at_max": float(dense.double().abs().flatten()[at]),
        "max_ulp_between": float(ulp_distance(fused, dense).max()),
        "max_ulp_fused_vs_fp64": float(ulp_distance(fused, reference).max()),
        "max_ulp_dense_vs_fp64": float(ulp_distance(dense, reference).max()),
    }
    report["within_1_ulp"] = max(
        report["max_ulp_between"], report["max_ulp_fused_vs_fp64"], report["max_ulp_dense_vs_fp64"]
    ) <= 1.0
    report["old_check_passes"] = report["max_abs_diff"] <= 0.01
    return report


if MAIN:
    tests.test_parity_report(parity_report, make_nf4_linear)

# %%

if MAIN:
    def parity_table(model: nn.Module, *, input_scale: float = 1.0, rows: int = 3, seed: int = 1) -> pd.DataFrame:
        reports = {}
        for name in intended_nf4_module_names(model):
            layer = model.get_submodule(name)
            generator = t.Generator(device="cuda").manual_seed(seed)
            inputs = input_scale * t.randn(rows, layer.in_features, generator=generator, device="cuda", dtype=t.bfloat16)
            report = parity_report(layer, inputs)
            with t.no_grad():
                fused = layer(inputs).double()
                # Diagnostic 1: an fp64 reference that uses the 4-bit weight decoded in fp32, never rounded to bf16.
                state = copy.copy(layer.weight.quant_state)
                state.dtype = t.float32
                weight_fp32 = bnb_functional.dequantize_4bit(layer.weight.data, state).double()
                report["fused_vs_fp64_fp32_weight"] = float(ulp_distance(fused, F.linear(inputs.double(), weight_fp32)).max())
                # Diagnostic 2: the fused path's error against the fp64 reference, in bf16 ULPs of sum_k |x_k W_jk|,
                # the size of the terms being added rather than of their (possibly cancelling) sum.
                weight = dequantize_bnb_weight(layer).double()
                error = (fused - F.linear(inputs.double(), weight)).abs()
                report["fused_err_in_ulps_of_terms"] = float((error / bf16_ulp(F.linear(inputs.double().abs(), weight.abs()))).max())
            reports[name.removeprefix("transformer.")] = report
        return pd.DataFrame(reports).T
    
    
    parity_model = load_nf4_model(device=device)
    parity = parity_table(parity_model)
    shown = parity.loc[["h.6.attn.attention.q_proj", "h.6.attn.attention.v_proj"]].copy()
    numeric = [c for c in parity.columns if c not in ("within_1_ulp", "old_check_passes")]
    shown.loc["worst of all 48 layers"] = parity[numeric].astype(float).max()
    shown.loc["worst of all 48 layers", "within_1_ulp"] = bool(parity["within_1_ulp"].all())
    shown.loc["worst of all 48 layers", "old_check_passes"] = bool(parity["old_check_passes"].all())
    print(shown.T.to_string(float_format=lambda v: f"{v:.5g}"))
    print(f"\nlayers failing the old 0.01 check: {int((~parity['old_check_passes'].astype(bool)).sum())} of {len(parity)}; "
          f"layers outside 1 ULP: {int((~parity['within_1_ulp'].astype(bool)).sum())} of {len(parity)}")
    for column in ("max_ulp_between", "fused_err_in_ulps_of_terms"):
        values = parity[column].astype(float)
        print(f"largest {column}: {values.max():.4g} in {values.idxmax()}; median over layers {values.median():.4g}")

# %%

if MAIN:
    PLAY_LAYER = "transformer.h.6.attn.attention.q_proj"
    PLAY_INPUT_SCALE = 1.0
    PLAY_COMPUTE_DTYPE = t.float32
    
    play_layer = copy.deepcopy(parity_model.get_submodule(PLAY_LAYER))
    play_layer.compute_dtype = PLAY_COMPUTE_DTYPE
    play_inputs = PLAY_INPUT_SCALE * t.randn(3, play_layer.in_features, generator=t.Generator(device="cuda").manual_seed(1), device="cuda", dtype=t.bfloat16)
    play_state = copy.copy(play_layer.weight.quant_state)
    play_state.dtype = t.float32
    with t.no_grad():
        play_fused = play_layer(play_inputs.to(PLAY_COMPUTE_DTYPE))
        # the dense path as before: the weight decoded to bf16, then cast
        play_dense = F.linear(play_inputs.to(PLAY_COMPUTE_DTYPE), dequantize_bnb_weight(play_layer).to(PLAY_COMPUTE_DTYPE))
        # the same, but with the weight decoded straight to fp32
        play_weight_fp32 = bnb_functional.dequantize_4bit(play_layer.weight.data, play_state)
        play_dense_fp32_weight = F.linear(play_inputs.to(PLAY_COMPUTE_DTYPE), play_weight_fp32.to(PLAY_COMPUTE_DTYPE))
    print(f"{PLAY_LAYER}, input scale {PLAY_INPUT_SCALE}, computing in {PLAY_COMPUTE_DTYPE}:")
    print(f"  largest |fused - dense|                   = {(play_fused - play_dense).abs().max().item():.3g}")
    print(f"  largest |fused - dense with fp32 weight|  = {(play_fused - play_dense_fp32_weight).abs().max().item():.3g}")
    print(f"  largest |output|                          = {play_dense.abs().max().item():.3g}")
    print(f"  weights that change when rounded to bf16: "
          f"{int((play_weight_fp32.to(t.bfloat16).float() != play_weight_fp32).sum())} of {play_weight_fp32.numel()}")
    del play_layer

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("c", points=2),
        "Q2": Interval("b", points=3),
        "Q3": Interval("e", points=3),
        "Q4": Interval("d", points=4),
        "Q5": Interval("a", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.1, 0.2, 0.3, 0.4],
        "Q2": [-100.0, -10.0, 10.0, 100.0],
        "Q3": [0.6, 0.75, 0.9, 0.99],
        "Q4": [0.01, 0.04, 0.08, 0.2],
        "Q5": [0.65, 0.8, 0.9, 0.99],
    }
    q: dict[str, Any] = {}
    
    q1_play = outlier_play(block_size=64, outlier=6.0)
    q["Q1"] = q1_play["weights_block_max"]
    
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    
    def nf4_scale_bytes(double_quant: bool) -> int:
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=double_quant,
                                    bnb_4bit_compute_dtype=t.bfloat16, bnb_4bit_quant_storage=t.uint8)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, quantization_config=config,
                                                     device_map={"": device.index or 0}, dtype=t.bfloat16)
        state = resident_training_state(model)
        del model
        gc.collect()
        return state["parameters"] + state["quant_state"]
    
    
    q2_extra = nf4_scale_bytes(double_quant=False) - nf4_scale_bytes(double_quant=True)
    q["Q2"] = q2_extra / 2**10  # KiB
    
    q3_runs = [run_arm("qlora", seed=seed, tokenizer=tokenizer, rank=2) for seed in SEEDS]
    q["Q3"] = statistics.fmean(r["template_transfer"] for r in q3_runs)
    
    q4_layer = parity_model.get_submodule("transformer.h.6.attn.attention.q_proj")
    q4_inputs = 4.0 * t.randn(3, q4_layer.in_features, generator=t.Generator(device="cuda").manual_seed(1), device="cuda", dtype=t.bfloat16)
    q4_report = parity_report(q4_layer, q4_inputs)
    q["Q4"] = q4_report["max_abs_diff"]
    
    q5_runs = [run_arm("qlora", seed=seed, tokenizer=tokenizer, steps=8) for seed in SEEDS]
    q["Q5"] = statistics.fmean(r["unseen_subject"] for r in q5_runs)
    
    print(f"Q1: {q['Q1']:.4f} -> {letter(q['Q1'], EDGES['Q1'])}   (block size 32: {play['weights_block_max']:.4f})")
    print(f"Q2: {q['Q2']:+.3f} KiB -> {letter(q['Q2'], EDGES['Q2'])}   ({q2_extra:+d} bytes; QLoRA's resident state "
          f"{runs['qlora'][0]['state']['total'] / 2**20:.3f} -> {(runs['qlora'][0]['state']['total'] + q2_extra) / 2**20:.3f} MiB)")
    print(f"Q3: {q['Q3']:.4f} -> {letter(q['Q3'], EDGES['Q3'])}   per seed {[r['template_transfer'] for r in q3_runs]}")
    print(f"Q4: {q['Q4']:.4f} -> {letter(q['Q4'], EDGES['Q4'])}   (ULPs between the paths: {q4_report['max_ulp_between']:.2f}; "
          f"largest |output| there {q4_report['output_at_max']:.3f})")
    print(f"Q5: {q['Q5']:.4f} -> {letter(q['Q5'], EDGES['Q5'])}   per seed {[r['unseen_subject'] for r in q5_runs]}")
    for name, value in q.items():
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    print("The written key matches these runs.")
    
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1": [("block 32", play["weights_block_max"])],
        "Q2": [("double quantization on", 0.0)],
        "Q3": [("rank 8", statistics.fmean(r["template_transfer"] for r in runs["qlora"]))],
        "Q4": [("scale 1", float(parity.loc["h.6.attn.attention.q_proj", "max_abs_diff"]))],
        "Q5": [("32 updates", statistics.fmean(r["unseen_subject"] for r in runs["qlora"]))],
    }
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.0), constrained_layout=True)
    for ax, name in zip(axes, ("Q1", "Q2", "Q3", "Q4", "Q5")):
        value, edges = q[name], EDGES[name]
        if edges[0] < 0:  # Q2: a signed change, drawn on a symmetric log axis
            left, right = 10 * edges[0], 10 * edges[-1]
            centers = [-316, -32, 0, 32, 316]
            ax.set_xscale("symlog", linthresh=10)
        else:
            left, right = 0, max(edges[-1] * 1.25, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
            bounds = [left, *edges, right]
            centers = [(bounds[i] + bounds[i + 1]) / 2 for i in range(5)]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text(centers[i], 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE[name]:
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(left, right), ylim=(0, 1), yticks=[])
    axes[1].set_xlabel("change in QLoRA's resident state (KiB)")
    plt.show()

# %%
