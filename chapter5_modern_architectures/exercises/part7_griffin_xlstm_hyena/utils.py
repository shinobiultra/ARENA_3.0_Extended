"""Plumbing for 5.7: PyTorch versions of the lesson's cores wrapped as mixers, the recall and parity tasks, the training loop and plots.

The methods themselves (the gates, the scalar and matrix memories, the long filters) are what you build in the notebook in NumPy.
The classes here repeat those equations in batched PyTorch, so that a model can train through them. The tests check each one against a NumPy core.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

N_KEYS, N_VALUES = 256, 16
TRAIN_LENGTHS = (16, 32, 64)
KINDS = ("softmax", "rglru", "slstm", "mlstm", "hyena", "hybrid")
CONTROLS = ("window", "mlp")
KIND_NAMES = {
    "softmax": "softmax attention", "rglru": "RG-LRU (Griffin)", "slstm": "sLSTM", "mlstm": "mLSTM", "hyena": "Hyena order 2",
    "hybrid": "hybrid (RG-LRU + local attention)", "window": "window-4 attention only", "mlp": "no mixing (MLP only)",
}
BLUE, ORANGE, GREEN, RED, GREY, PURPLE, BROWN, PINK = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c", "#8172b3", "#937860", "#da8bc3"
KIND_COLORS = {"softmax": BLUE, "rglru": ORANGE, "slstm": GREEN, "mlstm": RED, "hyena": PURPLE, "hybrid": BROWN, "window": GREY, "mlp": PINK}


@dataclass(frozen=True)
class TaskBatch:
    """What every position shows, and what the model should answer."""

    keys: Tensor  # (batch, seq) key id at every position (for parity: the bit)
    values: Tensor  # (batch, seq) value id at a write; N_VALUES (a "?" mark) at a query (for parity: always 0)
    answers: Tensor  # (batch, seq) the right answer at a labelled position; -100 where there is none


def mqar_batch(batch: int, seq_len: int, seed: int = 0) -> TaskBatch:
    """Multi-query associative recall of 5.6: seq_len // 2 distinct (key, value) writes, then every stored key asked once in random order."""
    n_pairs = seq_len // 2
    gen = t.Generator().manual_seed(seed)
    keys = t.rand(batch, N_KEYS, generator=gen).argsort(-1)[:, :n_pairs]
    values = t.randint(0, N_VALUES, (batch, n_pairs), generator=gen)
    order = t.rand(batch, n_pairs, generator=gen).argsort(-1)
    query_keys, answers = keys.gather(1, order), values.gather(1, order)
    return TaskBatch(
        keys=t.cat([keys, query_keys], dim=1),
        values=t.cat([values, t.full_like(query_keys, N_VALUES)], dim=1),
        answers=t.cat([t.full_like(keys, -100), answers], dim=1),
    )


def parity_batch(batch: int, seq_len: int, seed: int = 0) -> TaskBatch:
    """Parity of 5.5: random bits, labelled at every position by the parity of the number of 1s so far."""
    bits = t.randint(0, 2, (batch, seq_len), generator=t.Generator().manual_seed(seed))
    return TaskBatch(keys=bits, values=t.zeros_like(bits), answers=bits.cumsum(-1) % 2)


TASKS: dict[str, Callable[..., TaskBatch]] = {"MQAR": mqar_batch, "parity": parity_batch}
CHANCE = {"MQAR": 1 / N_VALUES, "parity": 0.5}


# ---------------------------------------------------------------------------------------------- the cores, batched
def causal_mask(seq: int, device) -> Tensor:
    """(seq, seq) boolean mask, True where position t may read position s (s <= t)."""
    return t.ones(seq, seq, dtype=t.bool, device=device).tril()


def decayed_sum(log_decay: Tensor, writes: Tensor) -> Tensor:
    """h_t = sum_{s<=t} exp(L_t - L_s) writes_s with L the running sum of log_decay: the RG-LRU scan, for every channel at once.

    Shapes (batch, seq, channel). Written as one (seq, seq) weighting per channel instead of a loop, so that it is fast to train.
    """
    cum = log_decay.cumsum(1)
    seq = cum.shape[1]
    diff = cum[:, :, None, :] - cum[:, None, :, :]
    weight = t.where(causal_mask(seq, cum.device)[None, :, :, None], diff, t.full_like(diff, -t.inf)).exp()
    return (weight * writes[:, None, :, :]).sum(2)


def rg_coefficients_torch(gate_logits: Tensor, decay_parameter: Tensor, c: float = 8.0) -> Tensor:
    """Part 1's rg_coefficients, in PyTorch: exp(-c softplus(Lambda) sigmoid(gate))."""
    return t.exp(-c * F.softplus(decay_parameter) * t.sigmoid(gate_logits))


def slstm_memory(z: Tensor, log_i: Tensor, log_f: Tensor, output_gate: Tensor) -> Tensor:
    """Part 2's normalized scalar memory c/n for every channel, as a softmax over the writes.

    The write s has weight exp(log_i_s + sum of log_f from s+1 to t) at time t; dividing by the sum of the weights cancels the forget
    products' common part, so h_t is a softmax over s <= t of (log_i_s - F_s) with F the running sum of log_f.
    """
    forget_sum = log_f.cumsum(1)
    scores = (log_i - forget_sum)[:, None, :, :].expand(-1, z.shape[1], -1, -1)
    scores = scores.masked_fill(~causal_mask(z.shape[1], z.device)[None, :, :, None], -t.inf)
    return output_gate * (scores.softmax(2) * z[:, None, :, :]).sum(2)


def mlstm_memory(q: Tensor, k: Tensor, v: Tensor, input_gate: Tensor, forget_gate: Tensor) -> Tensor:
    """Part 2's mLSTM in its parallel form. q, k (batch, seq, dk), v (batch, seq, dv); gates (batch, seq), already activated and non-negative."""
    forget_sum = forget_gate.clamp_min(1e-6).log().cumsum(1)
    seq = q.shape[1]
    log_w = forget_sum[:, :, None] - forget_sum[:, None, :] + input_gate.clamp_min(1e-6).log()[:, None, :]
    weights = t.where(causal_mask(seq, q.device)[None], log_w, t.full_like(log_w, -t.inf)).exp()
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(k.shape[-1]) * weights
    return (scores @ v) / scores.sum(-1, keepdim=True).abs().clamp_min(1.0)


def fft_causal_convolution_torch(x: Tensor, kernel: Tensor) -> Tensor:
    """Part 3's causal channelwise convolution, in PyTorch. x (batch, seq, channel), kernel (kernel_len, channel)."""
    n = x.shape[1] + kernel.shape[0] - 1
    size = 1 << (n - 1).bit_length()
    spectrum = t.fft.rfft(x, n=size, dim=1) * t.fft.rfft(kernel, n=size, dim=0)[None]
    return t.fft.irfft(spectrum, n=size, dim=1)[:, : x.shape[1]]


def hyena_core(values: Tensor, gate1: Tensor, gate2: Tensor, filter1: Tensor, filter2: Tensor) -> Tensor:
    """Part 3's order-two operator in PyTorch: gate2 * conv(gate1 * conv(values, filter1), filter2)."""
    return gate2 * fft_causal_convolution_torch(gate1 * fft_causal_convolution_torch(values, filter1), filter2)


def local_attention_torch(q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
    """Sliding-window causal softmax attention. q, k, v (batch, heads, seq, d)."""
    seq = q.shape[-2]
    pos = t.arange(seq, device=q.device)
    allowed = (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < window)
    with sdpa_kernel(SDPBackend.MATH):  # the plain-PyTorch backend: slower than the fused ones, but its backward pass is deterministic
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


# ---------------------------------------------------------------------------------------------- the mixers
class RGLRUMixer(nn.Module):
    """Griffin's recurrent branch: linear, short causal convolution, RG-LRU, gated by GELU of a second linear, then an output linear."""

    def __init__(self, d: int, conv_width: int = 4):
        super().__init__()
        self.W_in, self.W_gate, self.W_out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.conv = nn.Conv1d(d, d, conv_width, groups=d, padding=conv_width - 1)
        self.recurrence_gate, self.input_gate = nn.Linear(d, d), nn.Linear(d, d)
        # a = exp(-8 softplus(Lambda) sigmoid(0)) starts between 0.9 and 0.999 over the channels, as in the Griffin paper
        a0 = t.linspace(0.9, 0.999, d)
        self.Lambda = nn.Parameter(t.log(t.expm1(-t.log(a0) / 4.0)))

    def forward(self, x: Tensor) -> Tensor:
        u = self.conv(self.W_in(x).transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        a = rg_coefficients_torch(self.recurrence_gate(x), self.Lambda)
        h = decayed_sum(a.clamp_min(1e-6).log(), t.sqrt((1 - a**2).clamp_min(1e-6)) * t.sigmoid(self.input_gate(x)) * u)
        return self.W_out(F.gelu(self.W_gate(x), approximate="tanh") * h)


class SLSTMMixer(nn.Module):
    """sLSTM memory with gates read from the input: z = tanh, exponential input gate, sigmoid forget gate, sigmoid output gate."""

    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(d, 4 * d)
        self.out = nn.Linear(d, d)
        with t.no_grad():  # start with forget gates near 1, so the memory is long
            self.proj.bias[2 * d : 3 * d] = 3.0

    def forward(self, x: Tensor) -> Tensor:
        z, log_i, f_pre, o = self.proj(x).chunk(4, dim=-1)
        return self.out(slstm_memory(t.tanh(z), log_i, F.logsigmoid(f_pre), t.sigmoid(o)))


class MLSTMMixer(nn.Module):
    """mLSTM matrix memory: queries, keys and values per head; scalar sigmoid input and forget gates per head; sigmoid output gate."""

    def __init__(self, d: int, heads: int = 2):
        super().__init__()
        self.heads, self.qkv = heads, nn.Linear(d, 3 * d)
        self.gates = nn.Linear(d, 2 * heads)
        self.out_gate, self.out = nn.Linear(d, d), nn.Linear(d, d)
        with t.no_grad():
            self.gates.bias[heads:] = 3.0

    def forward(self, x: Tensor) -> Tensor:
        b, seq, d = x.shape
        q, k, v = (a.reshape(b, seq, self.heads, -1).transpose(1, 2).reshape(b * self.heads, seq, -1) for a in self.qkv(x).chunk(3, -1))
        i_pre, f_pre = self.gates(x).chunk(2, -1)
        i = t.sigmoid(i_pre).transpose(1, 2).reshape(b * self.heads, seq)
        f = t.sigmoid(f_pre).transpose(1, 2).reshape(b * self.heads, seq)
        h = mlstm_memory(q, k, v, i, f).reshape(b, self.heads, seq, -1).transpose(1, 2).reshape(b, seq, d)
        return self.out(t.sigmoid(self.out_gate(x)) * h)


class ImplicitFilter(nn.Module):
    """Part 3's implicit filter: a sine-MLP of [t, cos(pi t), sin(pi t)] with t = lag / (reference_length - 1), times exp(-lag * decay) per channel."""

    def __init__(self, channels: int, hidden: int = 16, reference_length: int = 64, freq: float = 4.0):
        super().__init__()
        self.reference_length = reference_length
        self.W1 = nn.Parameter(t.randn(3, hidden) * freq / math.sqrt(3))
        self.W2 = nn.Parameter(t.randn(hidden, channels) / math.sqrt(hidden))
        self.log_decay = nn.Parameter(t.linspace(math.log(0.02), math.log(0.4), channels))

    def forward(self, length: int) -> Tensor:
        lag = t.arange(length, device=self.W1.device, dtype=self.W1.dtype)
        pos = lag / max(self.reference_length - 1, 1)
        feats = t.stack([pos, t.cos(t.pi * pos), t.sin(t.pi * pos)], -1)
        return (t.sin(feats @ self.W1) @ self.W2) * t.exp(-lag[:, None] * self.log_decay.exp())


class HyenaMixer(nn.Module):
    """Hyena order 2: three projections (a value and two gates), two implicit long filters, y = gate2 * conv(filter2, gate1 * conv(filter1, value))."""

    def __init__(self, d: int, reference_length: int = 64):
        super().__init__()
        self.proj, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.filter1, self.filter2 = ImplicitFilter(d, reference_length=reference_length), ImplicitFilter(d, reference_length=reference_length)

    def forward(self, x: Tensor) -> Tensor:
        v, g1, g2 = self.proj(x).chunk(3, -1)
        seq = x.shape[1]
        return self.out(hyena_core(v, g1, g2, self.filter1(seq), self.filter2(seq)))


class AttentionMixer(nn.Module):
    """Multi-head causal attention, over everything before (window=None) or over the last `window` positions."""

    def __init__(self, d: int, heads: int = 2, window: int | None = None):
        super().__init__()
        self.heads, self.window = heads, window
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x: Tensor) -> Tensor:
        b, seq, d = x.shape
        q, k, v = (a.reshape(b, seq, self.heads, -1).transpose(1, 2) for a in self.qkv(x).chunk(3, -1))
        if self.window is None:
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = local_attention_torch(q, k, v, self.window)
        return self.out(out.transpose(1, 2).reshape(b, seq, d))


class NoMixer(nn.Module):
    """The control with no communication between positions: each block is only its MLP."""

    def forward(self, x: Tensor) -> Tensor:
        return t.zeros_like(x)


def make_mixer(kind: str, d: int, window: int = 4, layer: int = 0) -> nn.Module:
    """The sequence mixer of layer `layer` for a kind of model. A hybrid is a recurrent layer followed by local attention."""
    if kind == "softmax":
        return AttentionMixer(d)
    if kind == "rglru":
        return RGLRUMixer(d)
    if kind == "slstm":
        return SLSTMMixer(d)
    if kind == "mlstm":
        return MLSTMMixer(d)
    if kind == "hyena":
        return HyenaMixer(d)
    if kind == "hybrid":
        return RGLRUMixer(d) if layer % 2 == 0 else AttentionMixer(d, window=window)
    if kind == "window":
        return AttentionMixer(d, window=window)
    if kind == "mlp":
        return NoMixer()
    raise ValueError(f"unknown kind {kind!r}")


class Block(nn.Module):
    """Pre-norm residual block: x + mixer(norm(x)), then x + MLP(norm(x))."""

    def __init__(self, mixer: nn.Module, d: int):
        super().__init__()
        self.mixer, self.norm1, self.norm2 = mixer, nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyLM(nn.Module):
    """Embed (key, value), a few blocks that differ only in the mixer, and a head over the N_VALUES answers."""

    def __init__(self, kind: str, d: int = 64, n_layers: int = 2, window: int = 4, seed: int = 0):
        super().__init__()
        t.manual_seed(seed)
        self.kind = kind
        self.key_emb, self.value_emb = nn.Embedding(N_KEYS, d), nn.Embedding(N_VALUES + 1, d)
        self.blocks = nn.ModuleList(Block(make_mixer(kind, d, window, layer), d) for layer in range(n_layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, N_VALUES)

    def forward(self, keys: Tensor, values: Tensor) -> Tensor:
        x = self.key_emb(keys) + self.value_emb(values)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------------------------- training
def train_model(
    model: TinyLM, task: str, steps: int = 1200, batch_size: int = 64, lr: float = 3e-3, seed: int = 0, device: str = "cpu",
) -> list[float]:
    """Train with a random length from TRAIN_LENGTHS at every step. Returns the loss at every step."""
    make_batch = TASKS[task]
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    losses = []
    for _ in range(steps):
        batch = make_batch(batch_size, int(rng.choice(TRAIN_LENGTHS)), seed=int(rng.integers(1 << 31)))
        logits = model(batch.keys.to(device), batch.values.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), batch.answers.to(device).flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


def train_suite(kinds, tasks, seeds, steps: int = 1200, device: str = "cpu", progress=None) -> dict[tuple[str, str], list[TinyLM]]:
    """Train one model for every (kind, task, seed). Returns {(kind, task): [model per seed]}, models in eval mode."""
    models: dict[tuple[str, str], list[TinyLM]] = {}
    jobs = [(kind, task, seed) for task in tasks for kind in kinds for seed in seeds]
    bar = progress(jobs, desc="training") if progress else jobs
    for kind, task, seed in bar:
        model = TinyLM(kind, seed=seed)
        train_model(model, task, steps=steps, seed=seed, device=device)
        models.setdefault((kind, task), []).append(model.eval())
    return models


# ---------------------------------------------------------------------------------------------- RecurrentGemma
RECURRENTGEMMA = "google/recurrentgemma-2b"
RECURRENTGEMMA_REVISION = "3620f4ca9c5d16ee56c00180474a3201ec7f734a"


def load_recurrentgemma_decay_parameters() -> dict[int, np.ndarray]:
    """The RG-LRU decay parameter Lambda of every recurrent layer of the released RecurrentGemma-2B, as {layer: (2560,) array}.

    The checkpoint is gated and about 11 GB, but each Lambda is 10 kB: this reads just those bytes from the safetensors shards
    with HTTP range requests (your Hugging Face token needs access to google/recurrentgemma-2b).
    """
    import json
    import struct

    from huggingface_hub import HfFileSystem, hf_hub_download

    weight_map = json.load(open(hf_hub_download(RECURRENTGEMMA, "model.safetensors.index.json", revision=RECURRENTGEMMA_REVISION)))["weight_map"]
    fs, files, headers, out = HfFileSystem(), {}, {}, {}
    for name, shard in weight_map.items():
        if not name.endswith("rg_lru.recurrent_param"):
            continue
        if shard not in files:
            files[shard] = fs.open(f"{RECURRENTGEMMA}/{shard}", revision=RECURRENTGEMMA_REVISION, block_size=1 << 16)
            n = struct.unpack("<Q", files[shard].read(8))[0]
            headers[shard] = (n, json.loads(files[shard].read(n)))
        n, header = headers[shard]
        start, stop = header[name]["data_offsets"]
        assert header[name]["dtype"] == "F32"
        files[shard].seek(8 + n + start)
        out[int(name.split(".")[2])] = np.frombuffer(files[shard].read(stop - start), dtype=np.float32).copy()
    return out


# ---------------------------------------------------------------------------------------------- plots
def plot_length_sweeps(results: dict[str, dict[str, np.ndarray]], lengths, train_max: int) -> None:
    """Accuracy against test length, one panel per task: mean over seeds with the seed range shaded; controls dashed."""
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results), 4.4), squeeze=False)
    for ax, (task, per_kind) in zip(axes[0], results.items()):
        for kind, runs in per_kind.items():
            runs = np.asarray(runs)
            is_control = kind in CONTROLS
            ax.plot(lengths, runs.mean(0), marker="o", markersize=4, linestyle="--" if is_control else "-", color=KIND_COLORS[kind], label=KIND_NAMES[kind])
            if not is_control:
                ax.fill_between(lengths, runs.min(0), runs.max(0), color=KIND_COLORS[kind], alpha=0.15)
        ax.axhline(CHANCE[task], color=RED, linestyle=":", linewidth=1, label="guessing")
        ax.axvline(train_max, color=GREY, linewidth=0.8)
        ax.set(xscale="log", xticks=list(lengths), xticklabels=[str(n) for n in lengths], ylim=(0, 1.02), xlabel="test sequence length",
               ylabel="accuracy at the labelled positions", title=f"{task}: trained on lengths up to {train_max}")
        ax.minorticks_off()
    axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout()
    plt.show()


def plot_traces(traces: dict[str, np.ndarray], controls: dict[str, np.ndarray], title: str) -> None:
    """Fraction of the first response left at each lag, one line per mechanism, controls dashed."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, trace in traces.items():
        ax.plot(trace, marker="o", markersize=4, label=name)
    for name, trace in controls.items():
        ax.plot(trace, linestyle="--", color=GREY, label=name)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(xlabel="lag after the write", ylabel="fraction of the first response", title=title)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str, ylabel: str, baselines: dict[str, float] | None = None) -> None:
    """One bar per quiz run, with named horizontal baselines."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(list(values), list(values.values()), color=BLUE)
    for (name, level), style in zip((baselines or {}).items(), [":", "--", "-."]):
        ax.axhline(level, color=RED, linestyle=style, label=name)
    ax.set(title=title, ylabel=ylabel)
    ax.tick_params(axis="x", labelsize=8)
    if baselines:
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def plot_decay_spectra(released: dict[int, np.ndarray], ours: dict[str, np.ndarray]) -> None:
    """Memory horizon of every RG-LRU channel (tokens until a write is at 1%, at a neutral gate): one box per released layer, and our trained blocks as lines."""
    fig, ax = plt.subplots(figsize=(9, 4))
    layers = sorted(released)
    ax.boxplot([np.log10(np.clip(released[layer], 1e-1, 1e9)) for layer in layers], positions=range(len(layers)), widths=0.6, showfliers=False)
    ax.set_xticks(range(len(layers)), [str(layer) for layer in layers])
    for (name, horizon), color in zip(ours.items(), [BLUE, ORANGE, GREEN, RED]):
        ax.axhline(np.log10(np.median(horizon)), color=color, linestyle="--", linewidth=1, label=f"median, {name}")
    ax.set(xlabel="RecurrentGemma-2B layer (boxes: 2,560 channels; whiskers: 1.5 x IQR)", ylabel="log10 horizon (tokens)", title="How far back does an RG-LRU channel remember?")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.show()
