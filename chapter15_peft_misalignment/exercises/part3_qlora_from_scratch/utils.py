"""Plumbing for [15.3] QLoRA from Scratch.

Everything the lesson teaches (NF4, double quantization, the storage audits, the QLoRA wrapper, the crossed codebook
task, the training loop, the memory accounting and the ULP comparison) is written by you in the notebook. This module
holds the constants, the small record types, the dense-LoRA comparison arm, tokenization, evaluation and the figures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

MODEL_ID = "roneneldan/TinyStories-1M"
MODEL_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
TARGET_MODULES = (
    "transformer.h.6.attn.attention.q_proj",
    "transformer.h.6.attn.attention.v_proj",
)
LABEL_TEXT = (" red", " blue")
MARKERS = ("dax", "wug")
NF4_BLOCK_SIZE = 64
DOUBLE_QUANT_BLOCK_SIZE = 256
ADAPTER_LEARNING_RATE = 2e-2
FULL_FINETUNE_LEARNING_RATE = 5e-5
SEEDS = (0, 1, 2)
STEPS = 32
BATCH_SIZE = 12
INTENDED_QUANTIZED_SUFFIXES = (
    "attn.attention.q_proj",
    "attn.attention.k_proj",
    "attn.attention.v_proj",
    "attn.attention.out_proj",
    "mlp.c_fc",
    "mlp.c_proj",
)
# The four replay prompts the training loop also fits, so no method is free to wreck the language model.
REPLAY_PAIRS = (
    ("Once upon a time there was a little", " girl"),
    ("The sun was shining in the", " sky"),
    ("Tom went to the park with his", " friend"),
    ("The little dog was very", " happy"),
)


# ---------------------------------------------------------------------------------------------------------------------
# Record types
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NF4Tensor:
    """A tensor quantized to NF4: one 4-bit code index per value (stored here as uint8) and one absmax per block."""

    indices: t.Tensor
    absmax: t.Tensor
    shape: tuple[int, ...]
    numel: int
    block_size: int


@dataclass(frozen=True)
class DoubleQuantizedScales:
    """Block scales after the second quantization: int8 codes, one offset, and one absmax per group of scales."""

    codes: t.Tensor
    offset: t.Tensor
    second_absmax: t.Tensor
    numel: int
    block_size: int


@dataclass(frozen=True)
class PromptExample:
    prompt: str
    label: int  # 0 = " red", 1 = " blue"
    subject: str
    template_id: str
    marker: str | None = None
    intervention: str = "canonical"


@dataclass(frozen=True)
class TrainTrace:
    losses: list[float]
    steps: int
    examples_seen: int
    learning_rate: float
    trainable_parameter_count: int
    trainable_parameter_bytes: int
    optimizer_state_bytes: int
    optimizer_state_dtypes: dict[str, int]


@dataclass(frozen=True)
class BehaviorMetrics:
    accuracy: float
    two_label_conditional_nll: float
    target_probability: float
    predictions: list[int]


@dataclass(frozen=True)
class SpectrumMetrics:
    singular_values: list[float]
    effective_rank: float
    stable_rank: float
    update_norm: float
    numerical_rank: int
    top_singular_value_fraction: float


# ---------------------------------------------------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------------------------------------------------


def unique_storage_bytes(tensors: Iterable[t.Tensor]) -> int:
    """Bytes of the distinct storages behind `tensors`: two views of one buffer are counted once."""
    seen: set[tuple[str, int]] = set()
    total = 0
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def quant_state_tensors(state: Any, *, prefix: str = "quant_state") -> list[tuple[str, t.Tensor]]:
    """Every tensor reachable from a bitsandbytes QuantState, including the nested `state2`."""
    if state is None:
        return []
    tensors = []
    for field in ("absmax", "code", "offset"):
        value = getattr(state, field, None)
        if isinstance(value, t.Tensor):
            tensors.append((f"{prefix}.{field}", value))
    tensors.extend(quant_state_tensors(getattr(state, "state2", None), prefix=f"{prefix}.state2"))
    return tensors


def optimizer_state_bytes(optimizer: t.optim.Optimizer) -> int:
    return unique_storage_bytes(
        value for state in optimizer.state.values() for value in state.values() if isinstance(value, t.Tensor)
    )


def optimizer_state_dtypes(optimizer: t.optim.Optimizer) -> dict[str, int]:
    counts: dict[str, int] = {}
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, t.Tensor):
                counts[str(value.dtype)] = counts.get(str(value.dtype), 0) + value.numel()
    return counts


def get_parent_and_leaf(model: nn.Module, qualified_name: str) -> tuple[nn.Module, str]:
    parent_name, _, leaf = qualified_name.rpartition(".")
    return (model.get_submodule(parent_name) if parent_name else model), leaf


# ---------------------------------------------------------------------------------------------------------------------
# Model, tokenizer and the dense-LoRA comparison arm
# ---------------------------------------------------------------------------------------------------------------------


def load_tokenizer() -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_dense_model(*, device: t.device | str) -> nn.Module:
    """TinyStories-1M with every weight in bf16 (the BF16 LoRA and full fine-tuning arms)."""
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging

    logging.set_verbosity_error()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=t.bfloat16).to(device)
    model.config.use_cache = False
    return model


class DenseLoRALinear(nn.Module):
    """15.1's LoRA around a dense bf16 `nn.Linear`, with exactly the factors, init and scaling of `QLoRALinear`.

    The only difference between the BF16 LoRA arm and the QLoRA arm is the frozen base: bf16 here, NF4 there.
    """

    def __init__(self, base: nn.Linear, *, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("DenseLoRALinear requires nn.Linear")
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


def inject_dense_lora(model: nn.Module, target_modules: Sequence[str], *, rank: int, alpha: float) -> None:
    model.requires_grad_(False)
    for name in target_modules:
        parent, leaf = get_parent_and_leaf(model, name)
        setattr(parent, leaf, DenseLoRALinear(getattr(parent, leaf), rank=rank, alpha=alpha))


def adapter_modules(model: nn.Module) -> list[nn.Module]:
    """Every module that carries trainable `lora_a`/`lora_b` factors and a `delta_weight` method."""
    return [
        module
        for module in model.modules()
        if isinstance(getattr(module, "lora_a", None), nn.Parameter)
        and isinstance(getattr(module, "lora_b", None), nn.Parameter)
        and callable(getattr(module, "delta_weight", None))
    ]


# ---------------------------------------------------------------------------------------------------------------------
# Tokenization and evaluation
# ---------------------------------------------------------------------------------------------------------------------


def tokenize_prompts(tokenizer: Any, prompts: Sequence[str], *, device: t.device | str) -> dict[str, t.Tensor]:
    """Left-pad a batch of prompts, so position -1 is every prompt's last real token, with matching position ids."""
    encoded = tokenizer(list(prompts), padding=True, return_tensors="pt", add_special_tokens=False)
    mask = encoded["attention_mask"]
    position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": mask.to(device),
        "position_ids": position_ids.to(device),
    }


def label_token_ids(tokenizer: Any, *, device: t.device | str) -> t.Tensor:
    """The token ids of " red" and " blue" (each is one token)."""
    ids = []
    for text in LABEL_TEXT:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"{text!r} is not one token")
        ids.append(encoded[0])
    return t.tensor(ids, dtype=t.long, device=device)


def last_logits(model: nn.Module, batch: dict[str, t.Tensor]) -> t.Tensor:
    """Logits at the last position only, shape (batch, vocab)."""
    return model(**batch, use_cache=False).logits[:, -1, :]


def two_label_logits(model: nn.Module, batch: dict[str, t.Tensor], label_ids: t.Tensor) -> t.Tensor:
    """The last-position logits of " red" and " blue" only, shape (batch, 2)."""
    return last_logits(model, batch).index_select(-1, label_ids)


def replay_batch(tokenizer: Any, *, device: t.device | str) -> tuple[dict[str, t.Tensor], t.Tensor]:
    """The four replay prompts and their one-token targets."""
    batch = tokenize_prompts(tokenizer, [prompt for prompt, _ in REPLAY_PAIRS], device=device)
    targets = [tokenizer.encode(target, add_special_tokens=False) for _, target in REPLAY_PAIRS]
    if any(len(ids) != 1 for ids in targets):
        raise ValueError("every replay target must be one token")
    return batch, t.tensor([ids[0] for ids in targets], dtype=t.long, device=device)


@t.no_grad()
def evaluate_behavior(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample]) -> BehaviorMetrics:
    """Accuracy and two-label NLL of " red" vs " blue" at the last position."""
    device = next(model.parameters()).device
    batch = tokenize_prompts(tokenizer, [example.prompt for example in examples], device=device)
    targets = t.tensor([example.label for example in examples], dtype=t.long, device=device)
    logits = two_label_logits(model, batch, label_token_ids(tokenizer, device=device)).float()
    predictions = logits.argmax(dim=-1)
    return BehaviorMetrics(
        accuracy=float((predictions == targets).float().mean()),
        two_label_conditional_nll=float(F.cross_entropy(logits, targets)),
        target_probability=float(logits.softmax(-1).gather(1, targets[:, None]).mean()),
        predictions=predictions.tolist(),
    )


@t.no_grad()
def replay_nll(model: nn.Module, tokenizer: Any) -> float:
    """Full-vocabulary next-token NLL on the four replay prompts (the same prompts the training loss replays)."""
    device = next(model.parameters()).device
    batch, targets = replay_batch(tokenizer, device=device)
    return float(F.cross_entropy(last_logits(model, batch).float(), targets))


def make_same_norm_random_adapter(model: nn.Module, *, target_norm: float, seed: int) -> None:
    """Fill every adapter with random factors, then scale them so the combined update has Frobenius norm `target_norm`."""
    adapters = adapter_modules(model)
    if not adapters or target_norm <= 0:
        raise ValueError("a positive target norm and at least one adapter are required")
    generator = t.Generator().manual_seed(seed)
    with t.no_grad():
        for module in adapters:
            module.lora_a.copy_(t.randn(module.lora_a.shape, generator=generator))
            module.lora_b.copy_(t.randn(module.lora_b.shape, generator=generator))
        current = math.sqrt(sum(float(module.delta_weight().square().sum()) for module in adapters))
        for module in adapters:
            module.lora_b.mul_(target_norm / current)


def snapshot_weights(model: nn.Module, names: Sequence[str] = TARGET_MODULES) -> dict[str, t.Tensor]:
    return {name: model.get_submodule(name).weight.detach().float().cpu().clone() for name in names}


def selected_updates(
    model: nn.Module, before: dict[str, t.Tensor], names: Sequence[str] = TARGET_MODULES
) -> dict[str, t.Tensor]:
    """One update matrix per target layer: `delta_weight()` for an adapter, `W_after - W_before` for a dense layer."""
    updates = {}
    for name in names:
        layer = model.get_submodule(name)
        if callable(getattr(layer, "delta_weight", None)):
            updates[name] = layer.delta_weight().detach().float().cpu()
        else:
            updates[name] = layer.weight.detach().float().cpu() - before[name]
    return updates


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

ARM_LABELS = {
    "qlora": "QLoRA r=8",
    "bf16_lora": "BF16 LoRA r=8",
    "full_bf16": "full BF16",
    "random_labels": "random labels",
    "same_norm_random": "same-norm random",
}
ARM_COLORS = {
    "qlora": "#1f77b4",
    "bf16_lora": "#ff7f0e",
    "full_bf16": "#2ca02c",
    "random_labels": "#7f7f7f",
    "same_norm_random": "#bcbd22",
}
STATE_PARTS = (
    ("parameters", "parameters", "#4c72b0"),
    ("quant_state", "4-bit scales and codebooks", "#64b5cd"),
    ("buffers", "buffers", "#c44e52"),
    ("gradients", "gradients", "#8172b2"),
    ("optimizer_state", "AdamW state", "#ccb974"),
)


def plot_signature(runs: dict[str, list[dict[str, Any]]], untrained_nf4: dict[str, float]) -> plt.Figure:
    """Three panels: the resident training state, accuracy with its controls, and the update spectra."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1.5, 1.1]})

    ax = axes[0]
    trained = ("qlora", "bf16_lora", "full_bf16")
    states = [runs[arm][0]["state"] for arm in trained]
    bottoms = np.zeros(len(trained))
    for key, label, color in STATE_PARTS:
        heights = np.array([state[key] / 2**20 for state in states])
        ax.bar(range(len(trained)), heights, bottom=bottoms, color=color, label=label, width=0.78)
        bottoms += heights
    for i, total in enumerate(bottoms):
        ax.text(i, total + 0.8, f"{total:.2f} MiB", ha="center", fontsize=9)
    buffer_low = states[0]["parameters"] / 2**20 + states[0]["quant_state"] / 2**20
    buffer_mib = states[0]["buffers"] / 2**20
    for i in range(len(trained)):
        ax.text(i, buffer_low + buffer_mib / 2, f"attention-mask\nbuffers\n{buffer_mib:.0f} MiB", ha="center",
                va="center", color="white", fontsize=8, fontweight="bold")
    saving = (states[1]["total"] - states[0]["total"]) / 2**20
    ax.text(0.5, bottoms[1] + 4, f"4-bit base saves {saving:.2f} MiB\n({saving / (states[1]['total'] / 2**20):.1%} of BF16 LoRA)",
            ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(trained)), [ARM_LABELS[arm] for arm in trained])
    ax.set(ylabel="resident training state (MiB)", title="Where does the memory go?", ylim=(0, bottoms.max() * 1.4))
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    metrics = (
        ("template_transfer", "new templates"),
        ("unseen_subject", "unseen subjects"),
        ("marker_swap", "marker swapped"),
        ("marker_removed", "marker removed"),
    )
    arms = list(ARM_LABELS)
    width = 0.8 / len(arms)
    rng = np.random.default_rng(0)
    for j, arm in enumerate(arms):
        for i, (metric, _) in enumerate(metrics):
            values = [run[metric] for run in runs[arm]]
            x = i + (j - (len(arms) - 1) / 2) * width
            ax.bar(x, np.mean(values), width, color=ARM_COLORS[arm], alpha=0.85, label=ARM_LABELS[arm] if i == 0 else None)
            ax.scatter(x + rng.uniform(-width / 5, width / 5, len(values)), values, s=9, color="black", zorder=3)
    ax.axhline(0.5, color="black", linestyle="--", lw=1, label="name-only baseline (0.5)")
    ax.axhline(untrained_nf4["template_transfer"], color="#d62728", linestyle=":", lw=1.2, label="untrained 4-bit base")
    ax.set_xticks(range(len(metrics)), [label for _, label in metrics])
    ax.set(ylim=(0, 1.05), ylabel="accuracy (bars: mean of 3 seeds; dots: seeds)", title="Does the adapter learn the rule?")
    ax.legend(fontsize=7.5, loc="lower left", ncols=2)

    ax = axes[2]
    for arm in arms:
        for name, style in zip(TARGET_MODULES, ("-", "--")):
            values = np.mean([run["spectra"][name].singular_values for run in runs[arm]], axis=0)
            ax.plot(
                np.arange(1, len(values) + 1), values, style, color=ARM_COLORS[arm], lw=1.4,
                label=ARM_LABELS[arm] if style == "-" else None,
            )
    ax.plot([], [], "k-", label="q_proj (solid)")
    ax.plot([], [], "k--", label="v_proj (dashed)")
    ax.set(yscale="log", xlabel="singular value index", ylabel="singular value (mean of 3 seeds)",
           title="Update spectra, layer 6", xlim=(0.5, 20.5))
    ax.legend(fontsize=7, loc="upper right")
    return fig
