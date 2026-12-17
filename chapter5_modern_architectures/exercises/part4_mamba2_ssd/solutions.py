# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

# %%

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

if MAIN:
    os.environ["TRITON_F32_DEFAULT"] = "ieee"

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import Image, display

chapter = "chapter5_modern_architectures"
root_dir = Path(__file__).resolve().parents[3]
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_mamba2_ssd.tests as tests

DIFFICULTY = 5
IMPORTANCE = 5
EXPECTED_RUNTIME = "about 3 minutes CPU for the complete solution path"
REQUIRES_GPU = True
REAL_MAMBA2_MODEL_ID = "state-spaces/mamba2-130m"
REAL_MAMBA2_REVISION = "3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49"

if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
if MAIN:
    t.set_grad_enabled(True)
if MAIN:
    t.set_float32_matmul_precision("highest")
if MAIN:
    print(f"PyTorch {t.__version__}; learner path = CPU")

# %%

def segment_sums(log_decay: t.Tensor) -> t.Tensor:
    """Return S[t, s] = sum(log_decay[s + 1 : t + 1]) for t >= s.

    Unlike a difference of cumulative sums, this construction does not
    subtract nearby large numbers. Entries above the diagonal are -inf so
    exponentiation produces a causal lower-triangular decay matrix.
    """

    if log_decay.ndim < 1:
        raise ValueError("log_decay must have a sequence axis")
    length = log_decay.shape[-1]
    repeated = log_decay.unsqueeze(-1).expand(*log_decay.shape, length)
    strict_lower = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device),
        diagonal=-1,
    )
    contributions = repeated.masked_fill(~strict_lower, 0)
    sums = contributions.cumsum(dim=-2)
    causal = t.tril(
        t.ones(length, length, dtype=t.bool, device=log_decay.device)
    )
    return sums.masked_fill(~causal, -t.inf)

if MAIN:
    tests.test_segment_sums_exact(segment_sums)

# %%

def expand_grouped_parameters(
    B: t.Tensor,
    C: t.Tensor,
    n_heads: int,
) -> tuple[t.Tensor, t.Tensor]:
    """Repeat each parameter group across its contiguous block of heads."""

    if B.shape != C.shape or B.ndim != 4:
        raise ValueError("B and C must both have shape [batch, length, groups, state]")
    n_groups = B.shape[2]
    if n_heads % n_groups != 0:
        raise ValueError("n_heads must be divisible by the number of groups")
    repeats = n_heads // n_groups
    return B.repeat_interleave(repeats, dim=2), C.repeat_interleave(repeats, dim=2)

def semiseparable_matrix(
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Materialize the causal SSD mixing matrix for every head.

    Shapes are log_decay [B, L, H], B/C [B, L, G, N], and output
    [B, H, L, L]. The matrix entry is C_t^T B_s times the product of
    transitions strictly after source s and through destination t.
    """

    if log_decay.ndim != 3:
        raise ValueError("log_decay must have shape [batch, length, heads]")
    B_heads, C_heads = expand_grouped_parameters(B, C, log_decay.shape[2])
    decay = segment_sums(log_decay.transpose(1, 2)).exp()
    content = t.einsum("bthn,bshn->bhts", C_heads, B_heads)
    return decay * content

if MAIN:
    tests.test_expand_grouped_parameters(expand_grouped_parameters)
if MAIN:
    tests.test_semiseparable_matrix_hand_oracle(semiseparable_matrix)

# %%

def ssd_recurrent(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    initial_state: t.Tensor | None = None,
    *,
    carry_scale: float = 1.0,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD as the literal recurrent state update.

    X has shape [B, L, H, P]. The state has shape [B, H, P, N]. Setting
    carry_scale to zero is a causal state-ablation control, not a different
    task: each token can still write and read its current contribution.
    """

    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    B_heads, C_heads = expand_grouped_parameters(B, C, X.shape[2])
    expected_state = (X.shape[0], X.shape[2], X.shape[3], B.shape[-1])
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    outputs = []
    for position in range(X.shape[1]):
        transition = log_decay[:, position].exp()[..., None, None]
        write = t.einsum(
            "bhp,bhn->bhpn",
            X[:, position],
            B_heads[:, position],
        )
        state = float(carry_scale) * transition * state + write
        outputs.append(
            t.einsum("bhn,bhpn->bhp", C_heads[:, position], state)
        )
    return t.stack(outputs, dim=1), state

if MAIN:
    tests.test_recurrent_ssd_hand_oracle(ssd_recurrent)

# %%

def ssd_quadratic(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
) -> t.Tensor:
    """Evaluate SSD through its full semiseparable attention-dual matrix."""

    mixing = semiseparable_matrix(log_decay, B, C)
    return t.einsum("bhts,bshp->bthp", mixing, X)

if MAIN:
    tests.test_quadratic_ssd_parity_and_causality(ssd_recurrent, ssd_quadratic)

# %%

def ssd_chunked(
    X: t.Tensor,
    log_decay: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    chunk_size: int,
    initial_state: t.Tensor | None = None,
) -> tuple[t.Tensor, t.Tensor]:
    """Evaluate SSD using diagonal blocks plus low-rank boundary states.

    The only recurrent loop is over chunks. Work inside each chunk is a
    quadratic tensor contraction, exposing the semiseparable block structure
    used by the hardware-aware Mamba-2 algorithm.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if X.ndim != 4 or log_decay.shape != X.shape[:3]:
        raise ValueError("X must be [batch, length, heads, head_dim]")
    batch, original_length, n_heads, head_dim = X.shape
    B_heads, C_heads = expand_grouped_parameters(B, C, n_heads)
    d_state = B_heads.shape[-1]

    pad = (-original_length) % chunk_size
    if pad:
        X = F.pad(X, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        B_heads = F.pad(B_heads, (0, 0, 0, 0, 0, pad))
        C_heads = F.pad(C_heads, (0, 0, 0, 0, 0, pad))

    length = X.shape[1]
    n_chunks = length // chunk_size
    Xc = X.reshape(batch, n_chunks, chunk_size, n_heads, head_dim)
    Bc = B_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Cc = C_heads.reshape(batch, n_chunks, chunk_size, n_heads, d_state)
    Ac = log_decay.reshape(batch, n_chunks, chunk_size, n_heads).permute(0, 3, 1, 2)
    A_prefix = Ac.cumsum(dim=-1)

    # Diagonal blocks: interactions whose source and destination share a chunk.
    intra_decay = segment_sums(Ac).exp()
    Y_diag = t.einsum(
        "bcqhn,bckhn,bhcqk,bckhp->bcqhp",
        Cc,
        Bc,
        intra_decay,
        Xc,
    )

    # Each chunk compresses all of its writes into one outgoing boundary state.
    decay_to_end = (A_prefix[..., -1:] - A_prefix).exp()
    chunk_writes = t.einsum(
        "bckhn,bhck,bckhp->bchpn",
        Bc,
        decay_to_end,
        Xc,
    )

    expected_state = (batch, n_heads, head_dim, d_state)
    state = (
        X.new_zeros(expected_state)
        if initial_state is None
        else initial_state.to(device=X.device, dtype=X.dtype)
    )
    if state.shape != expected_state:
        raise ValueError(f"initial_state must have shape {expected_state}")
    incoming_states = []
    for chunk in range(n_chunks):
        incoming_states.append(state)
        chunk_transition = A_prefix[:, :, chunk, -1].exp()[..., None, None]
        state = chunk_transition * state + chunk_writes[:, chunk]
    incoming = t.stack(incoming_states, dim=1)

    # Off-diagonal blocks: expand each incoming boundary state through its chunk.
    state_decay_out = A_prefix.exp()
    Y_off = t.einsum(
        "bcqhn,bchpn,bhcq->bcqhp",
        Cc,
        incoming,
        state_decay_out,
    )
    output = (Y_diag + Y_off).reshape(batch, length, n_heads, head_dim)
    return output[:, :original_length], state

if MAIN:
    tests.test_chunked_ssd_parity_state_and_gradients(ssd_recurrent, ssd_chunked)

# %%

def make_ssd_inputs(
    *,
    length: int = 32,
    batch: int = 2,
    n_heads: int = 4,
    n_groups: int = 2,
    head_dim: int = 3,
    d_state: int = 5,
    seed: int = 0,
    dtype: t.dtype = t.float64,
    device: t.device | str = "cpu",
) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    generator = t.Generator().manual_seed(seed)
    X = t.randn(batch, length, n_heads, head_dim, generator=generator, dtype=dtype)
    log_decay = -0.02 - 0.3 * t.rand(
        batch, length, n_heads, generator=generator, dtype=dtype
    )
    B = t.randn(batch, length, n_groups, d_state, generator=generator, dtype=dtype)
    C = t.randn(batch, length, n_groups, d_state, generator=generator, dtype=dtype)
    return tuple(value.to(device) for value in (X, log_decay, B, C))

def official_ssd_reference_parity(
    *,
    length: int = 32,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    """Compare against Listing 1 of the official Mamba repository (the installed package, or its copy in utils.py)."""

    try:
        from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete
    except ImportError:  # CPU setup without the optional CUDA extra: the same file, copied into utils.py
        from part4_mamba2_ssd.utils import ssd_minimal_discrete

    X, A, B, C = make_ssd_inputs(
        length=length,
        batch=1,
        n_heads=4,
        n_groups=1,
        head_dim=3,
        d_state=5,
        device=device,
    )
    B_heads, C_heads = expand_grouped_parameters(B, C, X.shape[2])
    ours, ours_state = ssd_chunked(X, A, B_heads, C_heads, chunk_size)
    official, official_state = ssd_minimal_discrete(
        X,
        A,
        B_heads,
        C_heads,
        chunk_size,
    )
    return {
        "output_max_abs_diff": float((ours - official).abs().max()),
        "final_state_max_abs_diff": float((ours_state - official_state).abs().max()),
    }

if MAIN:
    print(official_ssd_reference_parity())
if MAIN:
    tests.test_official_listing_one_parity(official_ssd_reference_parity)

# %%

def causal_depthwise_conv1d(
    X: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Causal depthwise cross-correlation for [batch, length, channels]."""

    if X.ndim != 3 or weight.ndim != 2 or weight.shape[0] != X.shape[-1]:
        raise ValueError("X must be [B,L,C] and weight must be [C,kernel]")
    channels, kernel_size = weight.shape
    padded = F.pad(X.transpose(1, 2), (kernel_size - 1, 0))
    return F.conv1d(
        padded,
        weight[:, None],
        bias=bias,
        groups=channels,
    ).transpose(1, 2)

def rms_norm_gated(
    Y: t.Tensor,
    gate: t.Tensor,
    weight: t.Tensor,
    eps: float = 1e-5,
) -> t.Tensor:
    """RMS-normalize the SSD output, then apply a SiLU gate."""

    normalized = Y * t.rsqrt(Y.square().mean(dim=-1, keepdim=True) + eps)
    return normalized * weight * F.silu(gate)

@dataclass(frozen=True)
class Mamba2Config:
    d_model: int = 12
    d_state: int = 4
    d_conv: int = 3
    expand: int = 1
    head_dim: int = 3
    n_groups: int = 1
    chunk_size: int = 8

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def n_heads(self) -> int:
        if self.d_inner % self.head_dim:
            raise ValueError("expand*d_model must be divisible by head_dim")
        return self.d_inner // self.head_dim

@dataclass
class Mamba2Cache:
    conv_state: t.Tensor
    ssm_state: t.Tensor


class Mamba2BlockFromScratch(nn.Module):
    """A small, readable Mamba-2 residual block built around chunked SSD."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        h, p, g, n = (
            config.n_heads,
            config.head_dim,
            config.n_groups,
            config.d_state,
        )
        if h % g:
            raise ValueError("n_heads must be divisible by n_groups")
        projection_size = 2 * config.d_inner + 2 * g * n + h
        self.in_proj = nn.Linear(config.d_model, projection_size, bias=False)
        conv_channels = config.d_inner + 2 * g * n
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((h,), -2.5))
        self.A_log = nn.Parameter(t.linspace(0.0, math.log(4.0), h))
        self.D = nn.Parameter(t.ones(h))
        self.norm_weight = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def _project(self, U: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        c = self.config
        projected = self.in_proj(U)
        return t.split(
            projected,
            [c.d_inner, c.d_inner + 2 * c.n_groups * c.d_state, c.n_heads],
            dim=-1,
        )

    def _mix_from_convolved(
        self,
        U: t.Tensor,
        Z: t.Tensor,
        XBC: t.Tensor,
        dt_logits: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, t.Tensor]:
        c = self.config
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], c.n_heads, c.head_dim)
        B = B.reshape(*B.shape[:2], c.n_groups, c.d_state)
        C = C.reshape(*C.shape[:2], c.n_groups, c.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, final_state = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                c.chunk_size,
            )
        else:
            Y, final_state = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = Y.reshape(*Y.shape[:2], c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        return U + self.out_proj(mixed), final_state

    def forward(
        self,
        U: t.Tensor,
        *,
        carry_scale: float = 1.0,
    ) -> t.Tensor:
        if U.ndim != 3 or U.shape[-1] != self.config.d_model:
            raise ValueError("U must have shape [batch, length, d_model]")
        Z, XBC, dt_logits = self._project(U)
        conv_weight = self.conv1d.weight[:, 0]
        XBC = F.silu(causal_depthwise_conv1d(XBC, conv_weight, self.conv1d.bias))
        output, _ = self._mix_from_convolved(
            U,
            Z,
            XBC,
            dt_logits,
            carry_scale=carry_scale,
        )
        return output

    def allocate_cache(
        self,
        batch_size: int,
        *,
        device: t.device | str,
        dtype: t.dtype,
    ) -> Mamba2Cache:
        c = self.config
        conv_channels = c.d_inner + 2 * c.n_groups * c.d_state
        return Mamba2Cache(
            conv_state=t.zeros(
                batch_size,
                conv_channels,
                c.d_conv,
                device=device,
                dtype=dtype,
            ),
            ssm_state=t.zeros(
                batch_size,
                c.n_heads,
                c.head_dim,
                c.d_state,
                device=device,
                dtype=dtype,
            ),
        )

    def step(
        self,
        U: t.Tensor,
        cache: Mamba2Cache,
        *,
        carry_scale: float = 1.0,
    ) -> tuple[t.Tensor, Mamba2Cache]:
        """Decode one token while updating convolution and SSM caches."""

        if U.ndim == 2:
            U = U[:, None]
        if U.ndim != 3 or U.shape[1] != 1:
            raise ValueError("step expects [batch, d_model] or [batch, 1, d_model]")
        c = self.config
        Z, XBC_raw, dt_logits = self._project(U)
        conv_state = t.cat(
            [cache.conv_state[..., 1:], XBC_raw[:, 0, :, None]],
            dim=-1,
        )
        conv_value = (
            conv_state * self.conv1d.weight[:, 0][None]
        ).sum(dim=-1) + self.conv1d.bias
        XBC = F.silu(conv_value[:, None])
        X, B, C = t.split(
            XBC,
            [c.d_inner, c.n_groups * c.d_state, c.n_groups * c.d_state],
            dim=-1,
        )
        X = X.reshape(U.shape[0], c.n_heads, c.head_dim)
        B = B.reshape(U.shape[0], c.n_groups, c.d_state)
        C = C.reshape(U.shape[0], c.n_groups, c.d_state)
        B_heads, C_heads = expand_grouped_parameters(B[:, None], C[:, None], c.n_heads)
        B_heads, C_heads = B_heads[:, 0], C_heads[:, 0]
        dt = F.softplus(dt_logits[:, 0] + self.dt_bias)
        transition = (dt * (-self.A_log.exp())).exp()[..., None, None]
        write = t.einsum("bhp,bhn->bhpn", X * dt[..., None], B_heads)
        ssm_state = float(carry_scale) * transition * cache.ssm_state + write
        Y = t.einsum("bhn,bhpn->bhp", C_heads, ssm_state)
        Y = Y + self.D[None, :, None] * X
        Y = Y.reshape(U.shape[0], 1, c.d_inner)
        mixed = rms_norm_gated(Y, Z, self.norm_weight)
        output = U + self.out_proj(mixed)
        return output, Mamba2Cache(conv_state=conv_state, ssm_state=ssm_state)

if MAIN:
    tests.test_mamba2_block_shape_and_causality(Mamba2BlockFromScratch, Mamba2Config)

# %%

if MAIN:
    tests.test_mamba2_step_cache_parity(Mamba2BlockFromScratch, Mamba2Config)

# %%

class LocalConvRecallModel(nn.Module):
    """A matched-width one-layer local baseline with no recurrent state."""

    def __init__(self, d_model: int = 12, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.input_proj = nn.Linear(4, d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size)
        self.readout = nn.Linear(d_model, 2)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        hidden = F.silu(self.input_proj(inputs))
        hidden = F.silu(
            F.conv1d(
                F.pad(hidden.transpose(1, 2), (self.kernel_size - 1, 0)),
                self.conv.weight,
                self.conv.bias,
            ).transpose(1, 2)
        )
        return self.readout(hidden[:, -1])

def make_delayed_recall_batch(
    batch_size: int,
    sequence_length: int,
    *,
    generator: t.Generator,
    device: t.device | str = "cpu",
    shuffled_labels: bool = False,
) -> tuple[t.Tensor, t.Tensor]:
    """Generate WRITE, distractor, READ sequences with exact binary labels."""

    if sequence_length < 8:
        raise ValueError("sequence_length must leave a real gap between WRITE and READ")
    labels = t.randint(0, 2, (batch_size,), generator=generator)
    inputs = 0.08 * t.randn(batch_size, sequence_length, 4, generator=generator)
    inputs[:, 0, 0] = labels.float().mul(2).sub(1)
    inputs[:, 0, 1] = 1.0
    inputs[:, -1, 2] = 1.0
    inputs[:, :, 3] = t.linspace(-1, 1, sequence_length)
    if shuffled_labels:
        labels = t.randint(0, 2, (batch_size,), generator=generator)
    return inputs.to(device), labels.to(device)

@t.inference_mode()
def evaluate_recall_model(
    model: nn.Module,
    *,
    sequence_length: int = 32,
    examples: int = 1024,
    seed: int = 100,
    carry_scale: float | None = None,
    device: t.device | str = "cpu",
) -> float:
    model.to(device).eval()
    generator = t.Generator().manual_seed(seed)
    inputs, labels = make_delayed_recall_batch(
        examples,
        sequence_length,
        generator=generator,
        device=device,
    )
    logits = (
        model(inputs, carry_scale=carry_scale)
        if carry_scale is not None
        else model(inputs)
    )
    return float(logits.argmax(dim=-1).eq(labels).float().mean())

@dataclass
class RecallExperiment:
    mamba_accuracy: float
    state_ablated_accuracy: float
    local_conv_accuracy: float
    shuffled_label_accuracy: float
    ood_length_accuracy: float
    mamba_losses: list[float]
    local_losses: list[float]
    shuffled_losses: list[float]

# %%

if MAIN:
    tests.test_delayed_recall_batch_semantics(make_delayed_recall_batch)

# %%

class TinyMamba2RecallModel(nn.Module):
    """A compact Mamba-2 mixer for the delayed-recall training organism."""

    def __init__(self, config: Mamba2Config = Mamba2Config()):
        super().__init__()
        self.config = config
        self.n_heads = 2
        self.head_dim = 2
        self.d_inner = self.n_heads * self.head_dim
        self.d_state = 2
        self.n_groups = 1
        projection_size = 2 * self.d_inner + 2 * self.d_state + self.n_heads
        self.in_proj = nn.Linear(4, projection_size, bias=False)
        conv_channels = self.d_inner + 2 * self.d_state
        self.conv1d = nn.Conv1d(
            conv_channels,
            conv_channels,
            config.d_conv,
            groups=conv_channels,
        )
        self.dt_bias = nn.Parameter(t.full((self.n_heads,), -4.0))
        self.A_log = nn.Parameter(t.log(t.tensor([0.1, 0.3])))
        self.D = nn.Parameter(t.ones(self.n_heads))
        self.norm_weight = nn.Parameter(t.ones(self.d_inner))
        self.readout = nn.Linear(self.d_inner, 2)

    def forward(self, inputs: t.Tensor, *, carry_scale: float = 1.0) -> t.Tensor:
        projected = self.in_proj(inputs)
        Z, XBC, dt_logits = t.split(
            projected,
            [self.d_inner, self.d_inner + 2 * self.d_state, self.n_heads],
            dim=-1,
        )
        XBC = F.silu(
            causal_depthwise_conv1d(
                XBC,
                self.conv1d.weight[:, 0],
                self.conv1d.bias,
            )
        )
        X, B, C = t.split(
            XBC,
            [self.d_inner, self.d_state, self.d_state],
            dim=-1,
        )
        X = X.reshape(*X.shape[:2], self.n_heads, self.head_dim)
        B = B.reshape(*B.shape[:2], self.n_groups, self.d_state)
        C = C.reshape(*C.shape[:2], self.n_groups, self.d_state)
        dt = F.softplus(dt_logits + self.dt_bias)
        log_decay = dt * (-self.A_log.exp())
        if carry_scale == 1.0:
            Y, _ = ssd_chunked(
                X * dt[..., None],
                log_decay,
                B,
                C,
                self.config.chunk_size,
            )
        else:
            Y, _ = ssd_recurrent(
                X * dt[..., None],
                log_decay,
                B,
                C,
                carry_scale=carry_scale,
            )
        Y = Y + self.D[None, None, :, None] * X
        Y = rms_norm_gated(
            Y.flatten(2),
            Z,
            self.norm_weight,
        )
        return self.readout(Y[:, -1])


def train_recall_model(
    model: nn.Module,
    *,
    steps: int,
    sequence_length: int = 32,
    batch_size: int = 48,
    learning_rate: float = 1e-2,
    seed: int = 0,
    shuffled_labels: bool = False,
    device: t.device | str = "cpu",
) -> list[float]:
    """Train a sequence model on the generated delayed-recall distribution."""

    t.manual_seed(seed)
    model.to(device).train()
    optimizer = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = t.Generator().manual_seed(seed + 1)
    losses = []
    for _ in range(steps):
        inputs, labels = make_delayed_recall_batch(
            batch_size,
            sequence_length,
            generator=generator,
            device=device,
            shuffled_labels=shuffled_labels,
        )
        logits = model(inputs)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def run_delayed_recall_experiment(
    *,
    steps: int = 100,
    sequence_length: int = 32,
    device: t.device | str = "cpu",
) -> RecallExperiment:
    """Train the Mamba-2 model and all three scientific controls."""

    t.manual_seed(0)
    config = Mamba2Config()
    mamba = TinyMamba2RecallModel(config)
    local = LocalConvRecallModel(config.d_model, config.d_conv)
    shuffled = TinyMamba2RecallModel(config)
    mamba_losses = train_recall_model(
        mamba,
        steps=steps,
        sequence_length=sequence_length,
        seed=0,
        device=device,
    )
    control_steps = steps
    local_losses = train_recall_model(
        local,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=1,
        device=device,
    )
    shuffled_losses = train_recall_model(
        shuffled,
        steps=control_steps,
        sequence_length=sequence_length,
        seed=2,
        shuffled_labels=True,
        device=device,
    )
    return RecallExperiment(
        mamba_accuracy=evaluate_recall_model(mamba, sequence_length=sequence_length, device=device),
        state_ablated_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=sequence_length,
            carry_scale=0.0,
            device=device,
        ),
        local_conv_accuracy=evaluate_recall_model(local, sequence_length=sequence_length, device=device),
        shuffled_label_accuracy=evaluate_recall_model(shuffled, sequence_length=sequence_length, device=device),
        ood_length_accuracy=evaluate_recall_model(
            mamba,
            sequence_length=2 * sequence_length,
            seed=101,
            device=device,
        ),
        mamba_losses=mamba_losses,
        local_losses=local_losses,
        shuffled_losses=shuffled_losses,
    )

if MAIN:
    tests.test_delayed_recall_batch_semantics(make_delayed_recall_batch)
if MAIN:
    tests.test_recall_training_updates_parameters(train_recall_model)

# %%

if MAIN:
    tests.test_tiny_recall_carry_intervention(TinyMamba2RecallModel)
    tests.test_recall_orchestration(run_delayed_recall_experiment)

# %%

class TinyCausalAttentionControl(nn.Module):
    """A real Transformer-style causal block near the learner Mamba-2 parameter count."""

    def __init__(self, d_model: int = 12, n_heads: int = 4):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("n_heads must divide d_model")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        batch, length, d_model = inputs.shape
        q, k, v = self.qkv(self.norm(inputs)).chunk(3, dim=-1)
        q, k, v = [
            value.reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
            for value in (q, k, v)
        ]
        scores = t.einsum("bhtp,bhsp->bhts", q, k) / math.sqrt(self.head_dim)
        future = t.triu(t.ones(length, length, dtype=t.bool, device=inputs.device), diagonal=1)
        pattern = scores.masked_fill(future, -t.inf).softmax(dim=-1)
        values = t.einsum("bhts,bhsp->bhtp", pattern, v)
        values = values.transpose(1, 2).reshape(batch, length, d_model)
        return inputs + self.out_proj(values)


class TinyMamba1Control(nn.Module):
    """A runnable Mamba-1-style block with channel-dependent transitions."""

    def __init__(self, d_model: int = 12, d_state: int = 4, d_conv: int = 3):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, d_conv, groups=d_model, bias=True)
        self.x_proj = nn.Linear(d_model, 1 + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(1, d_model, bias=True)
        self.A_log = nn.Parameter(t.arange(1, d_state + 1).float().log().repeat(d_model, 1))
        self.D = nn.Parameter(t.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        X, gate = self.in_proj(self.norm(inputs)).chunk(2, dim=-1)
        X = F.silu(causal_depthwise_conv1d(X, self.conv1d.weight[:, 0], self.conv1d.bias))
        raw_dt, B, C = self.x_proj(X).split([1, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(raw_dt))
        state = X.new_zeros(X.shape[0], self.d_model, self.d_state)
        outputs = []
        for position in range(X.shape[1]):
            decay = (-self.A_log.exp()[None] * dt[:, position, :, None]).exp()
            state = decay * state + X[:, position, :, None] * dt[:, position, :, None] * B[:, position, None]
            outputs.append((state * C[:, position, None]).sum(dim=-1))
        mixed = t.stack(outputs, dim=1) + self.D * X
        return inputs + self.out_proj(mixed * F.silu(gate))


def parameter_matched_control_counts() -> dict[str, int]:
    modules = {
        "Mamba-2": Mamba2BlockFromScratch(Mamba2Config()),
        "causal attention": TinyCausalAttentionControl(),
        "Mamba-1": TinyMamba1Control(),
    }
    return {
        name: sum(parameter.numel() for parameter in module.parameters())
        for name, module in modules.items()
    }

# %%

if MAIN:
    counts = parameter_matched_control_counts()
    print("parameter-matched controls:", counts)
    assert max(abs(value - counts["Mamba-2"]) / counts["Mamba-2"] for value in counts.values()) < .10

# %%

class BlockRecallModel(nn.Module):
    """Lift the 4 input features to d_model, apply one sequence-mixing block, read out the last position."""

    def __init__(self, block: nn.Module, d_model: int = 12):
        super().__init__()
        self.input_proj = nn.Linear(4, d_model)
        self.block = block
        self.readout = nn.Linear(d_model, 2)

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        return self.readout(self.block(self.input_proj(inputs))[:, -1])


@t.no_grad()
def slow_memory_init(block: nn.Module) -> nn.Module:
    """Start a recurrent block with slow decay (small dt, small A), so a bit written at position 0 survives 32 steps."""

    if hasattr(block, "dt_bias"):  # Mamba-2: one scalar transition per head
        block.dt_bias.fill_(-4.0)
        block.A_log.copy_(t.log(t.linspace(0.1, 0.3, block.A_log.numel())))
    if hasattr(block, "dt_proj"):  # Mamba-1: one transition per channel and state coordinate
        block.dt_proj.bias.fill_(-4.0)
        block.dt_proj.weight.mul_(0.1)
        block.A_log.copy_(t.log(t.linspace(0.1, 0.5, block.A_log.shape[1])).repeat(block.A_log.shape[0], 1))
    return block


def make_recall_models() -> dict[str, Any]:
    """Name -> function that builds one fresh classifier of each architecture."""

    return {
        "Mamba-2": lambda: BlockRecallModel(slow_memory_init(Mamba2BlockFromScratch(Mamba2Config()))),
        "attention": lambda: BlockRecallModel(TinyCausalAttentionControl()),
        "Mamba-1": lambda: BlockRecallModel(slow_memory_init(TinyMamba1Control())),
    }

# %%

def length_generalization(
    models: dict[str, Any],
    lengths: Iterable[int] = (16, 32, 64, 128, 256),
    *,
    seeds: Iterable[int] = (0, 1, 2),
    steps: int = 150,
    train_length: int = 32,
    examples: int = 512,
    device: t.device | str = "cpu",
) -> dict[str, dict[str, list[float]]]:
    """Train each architecture at `train_length` for every seed; return mean/min/max accuracy per test length."""

    lengths, seeds = list(lengths), list(seeds)
    results = {}
    for name, build in models.items():
        per_seed = []
        for seed in seeds:
            t.manual_seed(seed)
            model = build()
            train_recall_model(model, steps=steps, sequence_length=train_length, seed=seed, device=device)
            per_seed.append(
                [
                    evaluate_recall_model(model, sequence_length=length, examples=examples, device=device)
                    for length in lengths
                ]
            )
        accuracy = t.tensor(per_seed)
        results[name] = {
            "mean": accuracy.mean(0).tolist(),
            "min": accuracy.min(0).values.tolist(),
            "max": accuracy.max(0).values.tolist(),
        }
    return results

if MAIN:
    tests.test_length_generalization(length_generalization)

# %%

def make_length_figure(
    sweep: dict[str, dict[str, list[float]]],
    lengths: list[int],
    controls: RecallExperiment,
    output_path: str | Path,
) -> Path:
    """Recall against test length: mean line and seed range per architecture, with the failing controls on the same axes."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    colors = {"Mamba-2": "#2a9d8f", "attention": "#e76f51", "Mamba-1": "#6d597a"}
    for name, row in sweep.items():
        axis.plot(lengths, row["mean"], "o-", color=colors[name], label=f"{name} (mean of seeds)")
        axis.fill_between(lengths, row["min"], row["max"], color=colors[name], alpha=0.18)
    control_values = {
        "state-ablated Mamba-2": (controls.state_ablated_accuracy, "#d1495b"),
        "local convolution": (controls.local_conv_accuracy, "#b08900"),
        "shuffled labels": (controls.shuffled_label_accuracy, "#6c757d"),
    }
    for name, (value, color) in control_values.items():
        axis.plot([lengths[0], lengths[-1]], [value, value], linestyle=":", color=color, linewidth=1.8, label=f"control: {name} ({value:.2f})")
    axis.axvline(32, color="#333333", linestyle="--", linewidth=1, label="training length")
    axis.set_xscale("log", base=2)
    axis.set_xticks(lengths, [str(length) for length in lengths])
    axis.set_ylim(0.4, 1.05)
    axis.set_xlabel("test sequence length (trained at 32)")
    axis.set_ylabel("held-out recall accuracy")
    axis.set_title("Recall against test length: bands show the range over 3 seeds")
    axis.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path

# %%

if MAIN:
    sweep_lengths = [16, 32, 64, 128, 256]
    start_time = time.perf_counter()
    sweep = length_generalization(make_recall_models(), sweep_lengths)
    sweep_seconds = time.perf_counter() - start_time
    controls_at_32 = run_delayed_recall_experiment(steps=100)
    print(f"{'length':>14s}" + "".join(f"{length:>8d}" for length in sweep_lengths))
    for name, row in sweep.items():
        print(f"{name:>14s}" + "".join(f"{value:8.2f}" for value in row["mean"]) + "   (mean)")
        print(f"{'':>14s}" + "".join(f"{lo:4.2f}-{hi:<3.2f}" for lo, hi in zip(row["min"], row["max"])) + "   (min-max)")
    print(
        f"controls at length 32: state-ablated {controls_at_32.state_ablated_accuracy:.2f}, "
        f"local conv {controls_at_32.local_conv_accuracy:.2f}, shuffled labels {controls_at_32.shuffled_label_accuracy:.2f}"
    )
    print(f"sweep took {sweep_seconds:.0f} s on CPU")
    length_figure_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_length_generalization.png"
    make_length_figure(sweep, sweep_lengths, controls_at_32, length_figure_path)
    display(Image(filename=str(length_figure_path)))

# %%

@dataclass
class ScalingResult:
    lengths: list[int]
    recurrent_ms: list[float]
    quadratic_ms: list[float]
    chunked_ms: list[float]
    quadratic_matrix_mb: list[float]
    chunk_local_matrix_mb: list[float]

def _median_runtime_ms(
    function: Any,
    repeats: int,
    device: t.device | str,
) -> float:
    function()
    if t.device(device).type == "cuda":
        t.cuda.synchronize(t.device(device))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        if t.device(device).type == "cuda":
            t.cuda.synchronize(t.device(device))
        samples.append((time.perf_counter() - start) * 1000)
    return float(t.tensor(samples).median())

def measure_ssd_scaling(
    lengths: Iterable[int] = (32, 64, 128, 256),
    *,
    chunk_size: int = 16,
    repeats: int = 3,
    device: t.device | str = "cpu",
) -> ScalingResult:
    """Measure wall time and exact sizes of the dominant decay matrices."""

    lengths = list(lengths)
    recurrent_ms, quadratic_ms, chunked_ms = [], [], []
    quadratic_mb, chunk_mb = [], []
    for length in lengths:
        X, A, B, C = make_ssd_inputs(
            length=length,
            batch=1,
            n_heads=2,
            n_groups=1,
            head_dim=4,
            d_state=4,
            dtype=t.float32,
            device=device,
        )
        with t.inference_mode():
            recurrent_ms.append(
                _median_runtime_ms(
                    lambda: ssd_recurrent(X, A, B, C), repeats, device
                )
            )
            quadratic_ms.append(
                _median_runtime_ms(
                    lambda: ssd_quadratic(X, A, B, C), repeats, device
                )
            )
            chunked_ms.append(
                _median_runtime_ms(
                    lambda: ssd_chunked(X, A, B, C, chunk_size),
                    repeats,
                    device,
                )
            )
        bytes_per = X.element_size()
        quadratic_mb.append(1 * 2 * length * length * bytes_per / 2**20)
        padded = math.ceil(length / chunk_size) * chunk_size
        chunk_mb.append(1 * 2 * padded * chunk_size * bytes_per / 2**20)
    return ScalingResult(
        lengths,
        recurrent_ms,
        quadratic_ms,
        chunked_ms,
        quadratic_mb,
        chunk_mb,
    )

def exact_parity_metrics(
    *,
    length: int = 48,
    chunk_size: int = 8,
    device: t.device | str = "cpu",
) -> dict[str, float]:
    X, A, B, C = make_ssd_inputs(length=length, device=device)
    recurrent, recurrent_state = ssd_recurrent(X, A, B, C)
    quadratic = ssd_quadratic(X, A, B, C)
    chunked, chunked_state = ssd_chunked(X, A, B, C, chunk_size)
    return {
        "recurrent_quadratic_max_abs_diff": float((recurrent - quadratic).abs().max()),
        "recurrent_chunked_max_abs_diff": float((recurrent - chunked).abs().max()),
        "final_state_max_abs_diff": float((recurrent_state - chunked_state).abs().max()),
    }


def make_signature_figure(
    parity: dict[str, float],
    official_parity: dict[str, float],
    recall: RecallExperiment,
    scaling: ScalingResult,
    output_path: str | Path,
) -> Path:
    """Render the learner-facing evidence, controls, and scaling in one figure."""

    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    figure.patch.set_facecolor("#f7f7f5")
    for axis in axes.flat:
        axis.set_facecolor("#ffffff")
        axis.grid(axis="y", color="#d9d9d4", linewidth=0.8, alpha=0.65)

    errors = [
        parity["recurrent_quadratic_max_abs_diff"],
        parity["recurrent_chunked_max_abs_diff"],
        official_parity["output_max_abs_diff"],
    ]
    labels = ["recurrent vs\nquadratic", "recurrent vs\nchunked", "chunked vs\nofficial"]
    axes[0, 0].bar(labels, errors, color=["#2a6f97", "#2a9d8f", "#6d597a"])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("max absolute error (float64)")
    axes[0, 0].set_title("A  One operator, three factorizations")
    axes[0, 0].set_ylim(min(errors) * 0.7, max(errors) * 2.2)
    for index, value in enumerate(errors):
        axes[0, 0].annotate(
            f"{value:.1e}",
            (index, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    accuracy_labels = ["Mamba-2\nSSD", "state\nablated", "local\nconv", "shuffled\nlabels", "2x length\nOOD"]
    accuracies = [
        recall.mamba_accuracy,
        recall.state_ablated_accuracy,
        recall.local_conv_accuracy,
        recall.shuffled_label_accuracy,
        recall.ood_length_accuracy,
    ]
    axes[0, 1].bar(
        accuracy_labels,
        accuracies,
        color=["#2a9d8f", "#d1495b", "#e9c46a", "#8d99ae", "#2a6f97"],
    )
    axes[0, 1].axhline(0.5, color="#333333", linestyle="--", linewidth=1, label="chance")
    axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_ylabel("held-out accuracy")
    axes[0, 1].set_title("B  Recurrent state carries the delayed bit")
    axes[0, 1].legend(frameon=False, loc="upper right")
    for index, value in enumerate(accuracies):
        axes[0, 1].text(index, value + 0.025, f"{value:.3f}", ha="center", fontsize=9)

    axes[1, 0].plot(
        scaling.lengths,
        scaling.recurrent_ms,
        "o-",
        label="recurrent Python",
        color="#d1495b",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.quadratic_ms,
        "s-",
        label="full matrix",
        color="#6d597a",
    )
    axes[1, 0].plot(
        scaling.lengths,
        scaling.chunked_ms,
        "^-",
        label="chunked educational",
        color="#2a9d8f",
    )
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel("sequence length")
    axes[1, 0].set_ylabel("measured CPU wall time (ms, median)")
    axes[1, 0].set_title("C  Measured scaling (not a fused-kernel benchmark)")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].plot(
        scaling.lengths,
        scaling.quadratic_matrix_mb,
        "s-",
        label="full L x L decay matrix",
        color="#6d597a",
    )
    axes[1, 1].plot(
        scaling.lengths,
        scaling.chunk_local_matrix_mb,
        "^-",
        label="chunk-local decay blocks",
        color="#e76f51",
    )
    axes[1, 1].set_xscale("log", base=2)
    axes[1, 1].set_yscale("log", base=2)
    axes[1, 1].set_xlabel("sequence length")
    axes[1, 1].set_ylabel("materialized decay storage (MiB)")
    axes[1, 1].set_title("D  The quadratic working set is the real problem")
    axes[1, 1].legend(frameon=False)

    figure.suptitle(
        "Mamba-2 / SSD: exact duality, causal memory, and honest compute tradeoffs",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path

# %%

if MAIN:
    tests.test_scaling_storage_without_benchmark(measure_ssd_scaling, ScalingResult)
    tests.test_exact_metrics_on_hand_oracle(exact_parity_metrics)

# %%

if MAIN:
    parity = exact_parity_metrics(length=48, chunk_size=8)
if MAIN:
    official_parity = official_ssd_reference_parity(length=32, chunk_size=8)
if MAIN:
    recall_result = run_delayed_recall_experiment(steps=100)
if MAIN:
    tests.test_delayed_recall_scientific_controls(recall_result)
if MAIN:
    scaling_result = measure_ssd_scaling((64, 128, 256, 512, 1024), chunk_size=32, repeats=3)

if MAIN:
    signature_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_ssd_signature.png"
if MAIN:
    make_signature_figure(parity, official_parity, recall_result, scaling_result, signature_path)
if MAIN:
    display(Image(filename=str(signature_path)))

if MAIN:
    print("Numerical parity:", parity)
if MAIN:
    print("Official Listing 1 parity:", official_parity)
if MAIN:
    print("Held-out accuracies:")
if MAIN:
    print(f"  Mamba-2 SSD       {recall_result.mamba_accuracy:.3f}")
if MAIN:
    print(f"  state ablated     {recall_result.state_ablated_accuracy:.3f}")
if MAIN:
    print(f"  local convolution {recall_result.local_conv_accuracy:.3f}")
if MAIN:
    print(f"  shuffled labels   {recall_result.shuffled_label_accuracy:.3f}")
if MAIN:
    print(f"  doubled length    {recall_result.ood_length_accuracy:.3f}")

# %%

if MAIN:
    X_play, A_play, B_play, C_play = make_ssd_inputs(length=72, d_state=7, seed=21)
if MAIN:
    oracle_play, _ = ssd_recurrent(X_play, A_play, B_play, C_play)
if MAIN:
    for chunk_size in (4, 8, 16, 24):
        candidate, _ = ssd_chunked(X_play, A_play, B_play, C_play, chunk_size)
        print(f"chunk={chunk_size:2d} max error={(candidate-oracle_play).abs().max().item():.2e}")

# %%

if MAIN:
    PLAY_DECAY = 0.5
    PLAY_CARRY = 1.0
    PLAY_CHUNK_SIZE = 2
    play_x = t.tensor([2., 3., 5.], dtype=t.float64).reshape(1, 3, 1, 1)
    play_a = t.full((1, 3, 1), math.log(PLAY_DECAY), dtype=t.float64)
    play_bc = t.ones((1, 3, 1, 1), dtype=t.float64)
    play_y, play_state = ssd_recurrent(play_x, play_a, play_bc, play_bc, carry_scale=PLAY_CARRY)
    play_full = ssd_quadratic(play_x, play_a, play_bc, play_bc)
    play_chunk, play_boundary = ssd_chunked(play_x, play_a, play_bc, play_bc, PLAY_CHUNK_SIZE)
    play_ablated, _ = ssd_recurrent(play_x, play_a, play_bc, play_bc, carry_scale=0.)
    # The same-operator comparison uses unmodified carry in every schedule.
    play_reference, _ = ssd_recurrent(play_x, play_a, play_bc, play_bc)
    t.testing.assert_close(play_full, play_reference, atol=1e-12, rtol=0.)
    t.testing.assert_close(play_chunk, play_reference, atol=1e-12, rtol=0.)
    print("chosen carry outputs:", play_y.flatten().tolist(), "final state:", play_state.item())
    print("unmodified operator:", play_reference.flatten().tolist(), "ablated:", play_ablated.flatten().tolist())
    print("chunked final state:", play_boundary.item())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    image = axes[0].imshow(semiseparable_matrix(play_a, play_bc, play_bc)[0, 0].numpy(), vmin=0., vmax=1.)
    axes[0].set(xlabel="source token", ylabel="destination token", title="SSD mixing matrix (unmodified carry)", xticks=range(3), yticks=range(3))
    fig.colorbar(image, ax=axes[0], label="mixing weight")
    axes[1].plot(range(3), play_y.flatten().numpy(), "o-", label="chosen carry")
    axes[1].plot(range(3), play_reference.flatten().numpy(), "x--", label="unmodified recurrence")
    axes[1].plot(range(3), play_ablated.flatten().numpy(), "s:", label="carry ablated")
    axes[1].set(xlabel="token position", ylabel="output", title="Current writes versus retained memory", xticks=range(3))
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    plt.show()

# %%

def official_checkpoint_manifest() -> dict[str, Any]:
    """Read the pinned official Mamba-2 config without downloading its weights."""

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(
        REAL_MAMBA2_MODEL_ID,
        "config.json",
        revision=REAL_MAMBA2_REVISION,
    )
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return {
        "model_id": REAL_MAMBA2_MODEL_ID,
        "revision": REAL_MAMBA2_REVISION,
        "d_model": config["d_model"],
        "n_layer": config["n_layer"],
        "vocab_size": config["vocab_size"],
        "ssm_layer": config["ssm_cfg"]["layer"],
    }

if MAIN:
    print(official_checkpoint_manifest())

# %%

def exact_gradient_parity_metrics(seed: int = 17, device: str | t.device = "cpu") -> dict[str, float]:
    """Compare gradients from the recurrent, quadratic, and chunked schedules."""

    base = make_ssd_inputs(length=12, seed=seed, device=device)
    variants = [tuple(value.clone().requires_grad_() for value in base) for _ in range(3)]
    recurrent = ssd_recurrent(*variants[0])[0]
    quadratic = ssd_quadratic(*variants[1])
    chunked = ssd_chunked(*variants[2], chunk_size=4)[0]
    gradients = [
        t.autograd.grad(output.square().mean(), inputs)
        for output, inputs in zip((recurrent, quadratic, chunked), variants, strict=True)
    ]

    def difference(left: tuple[t.Tensor, ...], right: tuple[t.Tensor, ...]) -> float:
        return max(float((a - b).abs().max().detach()) for a, b in zip(left, right, strict=True))

    return {
        "recurrent_quadratic_gradient_max_abs_diff": difference(gradients[0], gradients[1]),
        "recurrent_chunked_gradient_max_abs_diff": difference(gradients[0], gradients[2]),
    }


class TinyStackedMamba2LM(nn.Module):
    """A small token LM built from the same learner-authored cached blocks."""

    def __init__(self, vocab_size: int = 47, n_layers: int = 2, config: Mamba2Config | None = None):
        super().__init__()
        self.config = config or Mamba2Config()
        self.embedding = nn.Embedding(vocab_size, self.config.d_model)
        self.layers = nn.ModuleList(
            [Mamba2BlockFromScratch(self.config) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        hidden = self.embedding(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.lm_head(self.final_norm(hidden))

    def forward_recurrent(self, input_ids: t.Tensor) -> tuple[t.Tensor, list[Mamba2Cache]]:
        batch = input_ids.shape[0]
        caches = [
            layer.allocate_cache(
                batch,
                device=input_ids.device,
                dtype=self.embedding.weight.dtype,
            )
            for layer in self.layers
        ]
        logits = []
        for position in range(input_ids.shape[1]):
            hidden = self.embedding(input_ids[:, position])
            next_caches = []
            for layer, cache in zip(self.layers, caches, strict=True):
                hidden, cache = layer.step(hidden, cache)
                next_caches.append(cache)
            caches = next_caches
            logits.append(self.lm_head(self.final_norm(hidden)))
        return t.cat(logits, dim=1), caches

if MAIN:
    tests.test_recurrent_quadratic_chunked_gradient_parity(exact_gradient_parity_metrics)
if MAIN:
    tests.test_tiny_stacked_lm_full_vs_recurrent_cache(TinyStackedMamba2LM)

# %%

if MAIN:
    gradient_metrics = exact_gradient_parity_metrics()
if MAIN:
    print("gradient parity:", gradient_metrics)
if MAIN:
    assert max(gradient_metrics.values()) < 1e-11

if MAIN:
    t.manual_seed(19)
if MAIN:
    tiny_lm = TinyStackedMamba2LM(vocab_size=47, n_layers=2).eval()
if MAIN:
    tiny_ids = t.randint(0, 47, (2, 16))
if MAIN:
    with t.inference_mode():
        full_logits = tiny_lm(tiny_ids)
        cache_logits, layer_caches = tiny_lm.forward_recurrent(tiny_ids)
if MAIN:
    cache_error = float((full_logits - cache_logits).abs().max())
if MAIN:
    print("stacked LM logits:", tuple(full_logits.shape), "| cache error:", cache_error)
if MAIN:
    assert cache_error < 2e-6 and len(layer_caches) == 2

# %%

import gc

REAL_MAMBA2_PROMPT_TOKEN_IDS = ((46, 31834, 3210, 476), (510, 5798, 2206, 327))

@dataclass(frozen=True)
class ReleasedMamba2Config:
    vocab_size: int = 50288
    d_model: int = 768
    n_layers: int = 24
    d_inner: int = 1536
    n_heads: int = 24
    head_dim: int = 64
    d_state: int = 128
    n_groups: int = 1
    d_conv: int = 4
    chunk_size: int = 8
    eps: float = 1e-5

    @property
    def conv_dim(self) -> int:
        return self.d_inner + 2 * self.n_groups * self.d_state

    @property
    def projection_size(self) -> int:
        return 2 * self.d_inner + 2 * self.n_groups * self.d_state + self.n_heads


class ReleasedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float()
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


class ReleasedGatedRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(width))
        self.eps = eps

    def forward(self, inputs: t.Tensor, gate: t.Tensor) -> t.Tensor:
        dtype = inputs.dtype
        values = inputs.float() * F.silu(gate.float())
        values = values * t.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * values.to(dtype)


class ReleasedMamba2MixerFromScratch(nn.Module):
    """Faithful unfused Mamba-2 mixer matching the released 130M tensor schema."""

    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, config.projection_size, bias=False)
        self.conv1d = nn.Conv1d(
            config.conv_dim,
            config.conv_dim,
            config.d_conv,
            groups=config.conv_dim,
            bias=True,
        )
        self.dt_bias = nn.Parameter(t.empty(config.n_heads))
        self.A_log = nn.Parameter(t.empty(config.n_heads))
        self.D = nn.Parameter(t.ones(config.n_heads))
        self.norm = ReleasedGatedRMSNorm(config.d_inner, config.eps)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        dtype = hidden.dtype
        gate, XBC, raw_dt = self.in_proj(hidden).split(
            [self.config.d_inner, self.config.conv_dim, self.config.n_heads], dim=-1
        )
        XBC = F.silu(causal_depthwise_conv1d(XBC, self.conv1d.weight[:, 0], self.conv1d.bias))
        X, B, C = XBC.split(
            [
                self.config.d_inner,
                self.config.n_groups * self.config.d_state,
                self.config.n_groups * self.config.d_state,
            ],
            dim=-1,
        )
        batch, length, _ = X.shape
        X = X.reshape(batch, length, self.config.n_heads, self.config.head_dim).float()
        B = B.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        C = C.reshape(batch, length, self.config.n_groups, self.config.d_state).float()
        dt = F.softplus(raw_dt + self.dt_bias).float()
        continuous_A = -self.A_log.float().exp()
        Y, _ = ssd_chunked(
            X * dt[..., None],
            continuous_A[None, None] * dt,
            B,
            C,
            self.config.chunk_size,
        )
        Y = Y + self.D.float()[None, None, :, None] * X
        Y = self.norm(Y.reshape(batch, length, self.config.d_inner), gate)
        return self.out_proj(Y.to(dtype))


class ReleasedMamba2BlockFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.norm = ReleasedRMSNorm(config.d_model, config.eps)
        self.mixer = ReleasedMamba2MixerFromScratch(config)

    def forward(self, hidden: t.Tensor) -> t.Tensor:
        residual = hidden.float()
        normalized = self.norm(hidden.to(self.norm.weight.dtype))
        return residual + self.mixer(normalized)


class ReleasedMamba2BackboneFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [ReleasedMamba2BlockFromScratch(config) for _ in range(config.n_layers)]
        )
        self.norm_f = ReleasedRMSNorm(config.d_model, config.eps)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden = self.embeddings(input_ids)
        hidden_states = []
        for layer in self.layers:
            hidden = layer(hidden)
            hidden_states.append(hidden)
        hidden = self.norm_f(hidden)
        hidden_states.append(hidden)
        return hidden, tuple(hidden_states)


class ReleasedMamba2LMFromScratch(nn.Module):
    def __init__(self, config: ReleasedMamba2Config):
        super().__init__()
        self.backbone = ReleasedMamba2BackboneFromScratch(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: t.Tensor) -> tuple[t.Tensor, tuple[t.Tensor, ...]]:
        hidden, hidden_states = self.backbone(input_ids)
        logits = self.lm_head(hidden.to(self.lm_head.weight.dtype)).float()
        return logits, hidden_states


@dataclass(frozen=True)
class ReleasedCheckpointParity:
    mapped_tensor_count: int
    hidden_state_count: int
    hidden_max_abs_diff: float
    hidden_mean_abs_diff: float
    logits_max_abs_diff: float
    logits_mean_abs_diff: float
    top1_agreement: float
    reference_top_tokens: tuple[int, ...]
    learner_top_tokens: tuple[int, ...]


def native_to_released_state_dict(native: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    """Convert the release's single native-vs-HF embedding name difference."""

    mapped = {
        ("backbone.embeddings.weight" if key == "backbone.embedding.weight" else key): value.float()
        for key, value in native.items()
    }
    if len(mapped) != 219:
        raise AssertionError(f"expected 219 released tensors, found {len(mapped)}")
    return mapped


def _load_released_state_dict() -> dict[str, t.Tensor]:
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        REAL_MAMBA2_MODEL_ID,
        revision=REAL_MAMBA2_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin"],
    )
    native = t.load(
        Path(snapshot) / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    return native_to_released_state_dict(native)


def _released_hf_config():
    from transformers import Mamba2Config as HFMamba2Config

    from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

    # Transformers sends Mamba2's ops to the CUDA-only causal-conv1d and mamba-ssm kernels
    # whenever they are installed. Route CPU tensors to its own PyTorch implementation.
    route_cpu_mamba_ops_to_torch()
    return HFMamba2Config(
        vocab_size=50288,
        hidden_size=768,
        num_hidden_layers=24,
        expand=2,
        num_heads=24,
        head_dim=64,
        state_size=128,
        n_groups=1,
        conv_kernel=4,
        chunk_size=8,
        tie_word_embeddings=True,
        residual_in_fp32=True,
        use_bias=False,
        use_conv_bias=True,
    )


def verify_released_mamba2_parity(device: str | t.device = "cpu") -> ReleasedCheckpointParity:
    """Strictly map the 130M release and compare two independent implementations."""

    from transformers import Mamba2ForCausalLM

    state = _load_released_state_dict()
    with t.device("meta"):
        learner = ReleasedMamba2LMFromScratch(ReleasedMamba2Config())
        reference = Mamba2ForCausalLM(_released_hf_config())
    learner.load_state_dict(state, strict=True, assign=True)
    reference.load_state_dict(state, strict=True, assign=True)
    learner = learner.to(device).eval()
    reference = reference.to(device).eval()
    input_ids = t.tensor(REAL_MAMBA2_PROMPT_TOKEN_IDS, dtype=t.long, device=device)
    with t.inference_mode():
        learner_logits, learner_hidden = learner(input_ids)
        learner_embedding = learner.backbone.embeddings(input_ids)
        reference_output = reference(
            input_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    # Transformers lists the embedding output first, then each layer's output, with the final norm's output in place of
    # the last layer's: line ours up the same way.
    learner_states = (learner_embedding, *learner_hidden[:-2], learner_hidden[-1])
    hidden_differences = [
        (left.float() - right.float()).abs()
        for left, right in zip(learner_states, reference_output.hidden_states, strict=True)
    ]
    logits_difference = (learner_logits - reference_output.logits).abs()
    learner_top = learner_logits[:, -1].argmax(-1)
    reference_top = reference_output.logits[:, -1].argmax(-1)
    result = ReleasedCheckpointParity(
        mapped_tensor_count=len(state),
        hidden_state_count=len(hidden_differences),
        hidden_max_abs_diff=max(float(value.max()) for value in hidden_differences),
        hidden_mean_abs_diff=max(float(value.mean()) for value in hidden_differences),
        logits_max_abs_diff=float(logits_difference.max()),
        logits_mean_abs_diff=float(logits_difference.mean()),
        top1_agreement=float((learner_top == reference_top).float().mean()),
        reference_top_tokens=tuple(reference_top.cpu().tolist()),
        learner_top_tokens=tuple(learner_top.cpu().tolist()),
    )
    del learner, reference, state
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()
    return result

# %%

if MAIN:
    tests.test_released_mapping_on_synthetic_tensors(native_to_released_state_dict)
    tests.test_released_gate_order(ReleasedGatedRMSNorm)
    tests.test_released_mixer_on_tiny_zero_projection(ReleasedMamba2MixerFromScratch, ReleasedMamba2Config)
    tests.test_released_mixer_literal_scalar_oracle(ReleasedMamba2MixerFromScratch, ReleasedMamba2Config)
    tests.test_released_lm_on_tiny_configuration(ReleasedMamba2LMFromScratch, ReleasedMamba2Config)
    tests.test_checkpoint_parity_assembly_without_weights(verify_released_mamba2_parity, ReleasedCheckpointParity)

# %%

if MAIN:
    released_parity = verify_released_mamba2_parity("cpu")
if MAIN:
    for name, value in released_parity.__dict__.items():
        print(f"{name:28s}", value)
if MAIN:
    assert released_parity.mapped_tensor_count == 219
if MAIN:
    assert released_parity.hidden_state_count == 25
if MAIN:
    assert released_parity.hidden_max_abs_diff < .002
if MAIN:
    assert released_parity.logits_max_abs_diff < 5e-4
if MAIN:
    assert released_parity.top1_agreement == 1.0
if MAIN:
    assert released_parity.reference_top_tokens == released_parity.learner_top_tokens

# %%

def load_released_model(device: str | t.device = "cpu") -> "ReleasedMamba2LMFromScratch":
    """Build the 130M model from the pinned release (about 0.5 GB, downloaded once)."""

    from huggingface_hub import snapshot_download

    snapshot_download(
        REAL_MAMBA2_MODEL_ID,
        revision=REAL_MAMBA2_REVISION,
        allow_patterns=["config.json", "pytorch_model.bin"],
    )
    with t.device("meta"):
        model = ReleasedMamba2LMFromScratch(ReleasedMamba2Config())
    model.load_state_dict(_load_released_state_dict(), strict=True, assign=True)
    return model.to(device).eval()


@t.inference_mode()
def released_scan_inputs(
    model: "ReleasedMamba2LMFromScratch", tokens: t.Tensor, layer: int
) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    """Return (X [1,L,H,P], dt [1,L,H], log_decay [1,L,H], B [1,L,G,N], C [1,L,G,N]) as layer `layer` scans them."""

    hidden = model.backbone.embeddings(tokens)
    for block in model.backbone.layers[:layer]:
        hidden = block(hidden)
    block = model.backbone.layers[layer]
    mixer, config = block.mixer, block.mixer.config
    normalized = block.norm(hidden.to(block.norm.weight.dtype))
    _, XBC, raw_dt = mixer.in_proj(normalized).split([config.d_inner, config.conv_dim, config.n_heads], dim=-1)
    XBC = F.silu(causal_depthwise_conv1d(XBC, mixer.conv1d.weight[:, 0], mixer.conv1d.bias))
    X, B, C = XBC.split([config.d_inner, config.n_groups * config.d_state, config.n_groups * config.d_state], dim=-1)
    batch, length, _ = X.shape
    X = X.reshape(batch, length, config.n_heads, config.head_dim).float()
    B = B.reshape(batch, length, config.n_groups, config.d_state).float()
    C = C.reshape(batch, length, config.n_groups, config.d_state).float()
    dt = F.softplus(raw_dt + mixer.dt_bias).float()
    log_decay = -mixer.A_log.float().exp() * dt
    return X, dt, log_decay, B, C

# %%

def released_ssd_matrix(
    model: "ReleasedMamba2LMFromScratch", tokens: t.Tensor, layer: int, head: int
) -> t.Tensor:
    """The L x L semiseparable matrix of one head of one layer, so that M @ x is that head's scan output."""

    _, dt, log_decay, B, C = released_scan_inputs(model, tokens, layer)
    matrix = semiseparable_matrix(log_decay, B, C)[0, head]
    return matrix * dt[0, :, head][None, :]

if MAIN:
    tests.test_released_ssd_matrix(released_ssd_matrix, ReleasedMamba2Config, ReleasedMamba2LMFromScratch)

# %%

REAL_PROMPT_TOKEN_IDS = (510, 5798, 2206, 327, 253, 1111, 15, 2635, 253, 4370, 13, 665, 574, 644, 17390, 407, 253, 3289, 13, 23686, 598, 285, 21939, 264, 387, 253, 5798, 15)
REAL_PROMPT_TOKEN_STRINGS = (
    "The", " cat", " sat", " on", " the", " mat", ".", " Then", " the", " dog", ",", " who", " had", " been",
    " asleep", " by", " the", " fire", ",", " woke", " up", " and", " bark", "ed", " at", " the", " cat", ".",
)


def plot_released_matrices(
    matrices: dict[tuple[int, int], t.Tensor], output_path: str | Path
) -> Path:
    """Heatmaps of |M| for chosen (layer, head) pairs, rows = destination token, columns = source token."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(matrices), figsize=(5.2 * len(matrices), 5.2), constrained_layout=True, squeeze=False)
    for axis, ((layer, head), matrix) in zip(axes[0], matrices.items()):
        image = axis.imshow(matrix.abs().numpy(), cmap="viridis", vmin=0.0)
        axis.set_title(f"layer {layer}, head {head}")
        axis.set_xlabel("source token")
        axis.set_ylabel("destination token")
        axis.set_xticks(range(len(matrix)), REAL_PROMPT_TOKEN_STRINGS[: len(matrix)], rotation=90, fontsize=6)
        axis.set_yticks(range(len(matrix)), REAL_PROMPT_TOKEN_STRINGS[: len(matrix)], fontsize=6)
        figure.colorbar(image, ax=axis, shrink=0.8, label="|M[t, s]|")
    figure.suptitle("The attention matrix of a real SSM layer: mamba2-130m on a 28-token sentence")
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path

# %%

if MAIN:
    released_model = load_released_model()
    prompt_tokens = t.tensor([REAL_PROMPT_TOKEN_IDS])
    chosen_heads = [(0, 0), (12, 3), (23, 10)]
    real_matrices = {key: released_ssd_matrix(released_model, prompt_tokens, *key) for key in chosen_heads}
    for (layer, head), matrix in real_matrices.items():
        recent = sum(float(matrix[row, max(0, row - 3) : row + 1].abs().sum() / matrix[row].abs().sum()) for row in range(len(matrix))) / len(matrix)
        print(f"layer {layer:2d} head {head:2d}: mean share of |M| in the last 4 tokens = {recent:.2f}")
    real_matrix_path = root_dir / "chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/mamba2_real_layer_matrices.png"
    plot_released_matrices(real_matrices, real_matrix_path)
    display(Image(filename=str(real_matrix_path)))

# %%

if MAIN:
    TRY_LAYER, TRY_HEAD = 6, 5
    TRY_TEXT = None  # e.g. "The quick brown fox jumps over the lazy dog because it was bored."
    try_ids, try_strings = list(REAL_PROMPT_TOKEN_IDS), list(REAL_PROMPT_TOKEN_STRINGS)
    if TRY_TEXT is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
        try_ids = tokenizer(TRY_TEXT)["input_ids"]
        try_strings = [tokenizer.decode([i]) for i in try_ids]
    try_matrix = released_ssd_matrix(released_model, t.tensor([try_ids]), TRY_LAYER, TRY_HEAD)
    plt.figure(figsize=(5.5, 5.5))
    plt.imshow(try_matrix.abs().numpy(), cmap="viridis")
    plt.xticks(range(len(try_ids)), try_strings, rotation=90, fontsize=6)
    plt.yticks(range(len(try_ids)), try_strings, fontsize=6)
    plt.xlabel("source token")
    plt.ylabel("destination token")
    plt.title(f"mamba2-130m, layer {TRY_LAYER}, head {TRY_HEAD}")
    plt.colorbar(label="|M[t, s]|")
    plt.tight_layout()
    plt.show()

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",  # a ranking such as "MAMBA1 = MAMBA2 < ATTENTION"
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

if MAIN:
    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("a", points=4),
        "Q3": Ranking("MAMBA1 < MAMBA2 < ATTENTION"),
        "Q4": Interval("d", points=5),
        "Q5": Interval("c", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    def interval_letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]

    q1_value = float(segment_sums(t.log(t.tensor([0.9, 0.5, 0.25])))[2, 0].exp())
    q2_value = run_delayed_recall_experiment(steps=20).mamba_accuracy
    q3_sweep = length_generalization(make_recall_models(), [512])
    q3_values = {"MAMBA2": q3_sweep["Mamba-2"]["mean"][0], "ATTENTION": q3_sweep["attention"]["mean"][0], "MAMBA1": q3_sweep["Mamba-1"]["mean"][0]}
    Q4_WINDOW = 16
    long_tokens = t.tensor([REAL_PROMPT_TOKEN_IDS * 4])
    head_shares = []
    for head in range(24):
        matrix = released_ssd_matrix(released_model, long_tokens, 12, head).abs()
        rows = range(16, matrix.shape[0])
        head_shares.append(sum(float(matrix[i, i - Q4_WINDOW + 1 : i + 1].sum() / matrix[i].sum()) for i in rows) / len(rows))
    q4_value = sum(head_shares) / len(head_shares)
    generator = t.Generator().manual_seed(0)
    q5_log_decay = -(t.rand(64, generator=generator) * 0.5)
    exact_decay = segment_sums(q5_log_decay.double()).exp()
    cs = q5_log_decay.float().cumsum(0) + 1e4
    causal = t.ones(64, 64, dtype=t.bool).tril()
    naive_decay = (cs[:, None] - cs[None, :]).masked_fill(~causal, -float("inf")).exp()
    q5_value = float((naive_decay.double() - exact_decay).abs().max())

    print(f"Q1 exp(S[2, 0]) = {q1_value:.4f}")
    print(f"Q2 recall after 20 steps = {q2_value:.3f}")
    print("Q3 accuracy at 512 (mean, min, max):", {k: (round(v["mean"][0], 3), round(v["min"][0], 3), round(v["max"][0], 3)) for k, v in q3_sweep.items()})
    print(f"Q4 mean share within the last {Q4_WINDOW} tokens = {q4_value:.3f} (heads {min(head_shares):.2f} to {max(head_shares):.2f})")
    print(f"Q5 max |naive - exact| = {q5_value:.2e}")

    measured_key = {
        "Q1": interval_letter(q1_value, (0.05, 0.2, 0.35, 0.6)),
        "Q2": interval_letter(q2_value, (0.6, 0.75, 0.9, 0.99)),
        "Q3": Ranking.from_values(q3_values, eps=0.05).key_text,
        "Q4": interval_letter(q4_value, (0.3, 0.6, 0.75, 0.9)),
        "Q5": interval_letter(q5_value, (1e-6, 1e-4, 1e-2, 1.0)),
    }
    for question, written in quiz.questions.items():
        points, _ = written.grade(measured_key[question])
        assert points == written.out_of, f"{question}: the key says {written.key_text}, the runs say {measured_key[question]}"
    print("The written key matches the key runs.")

# %%

if MAIN:
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        fused_available = t.cuda.is_available()
    except ImportError:
        fused_available = False
    if not fused_available:
        print("The fused kernels need a CUDA GPU and the optional extra. Install with: uv sync --extra cuda-kernels")
    else:
        X_f, A_f, B_f, C_f = make_ssd_inputs(length=256, batch=2, n_heads=4, n_groups=1, head_dim=16, d_state=16, dtype=t.float32, device="cuda")
        ours, _ = ssd_chunked(X_f, A_f, B_f, C_f, 64)
        # The fused kernel takes dt and the continuous A separately and scales x by dt itself: use A = -1, dt = -log_decay.
        dt_f = -A_f
        fused = mamba_chunk_scan_combined(X_f / dt_f[..., None], dt_f, -t.ones(X_f.shape[2], device="cuda"), B_f, C_f, chunk_size=64)
        print(f"max |ours - fused kernel| = {float((ours - fused).abs().max()):.2e} (float32, length 256)")

# %%
