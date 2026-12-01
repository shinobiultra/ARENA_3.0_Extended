# %%


import gc
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part3_mamba_from_scratch"
root_dir = Path(__file__).resolve().parents[3]
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part3_mamba_from_scratch.tests as tests
import part3_mamba_from_scratch.utils as utils

MAIN = __name__ == "__main__"

REAL_MAMBA_MODEL_ID = "state-spaces/mamba-130m-hf"
REAL_MAMBA_REVISION = "1e76775f628fbf1350fbe4dbb3d971ba64af25a1"

# %%

def stable_continuous_A(A_log: t.Tensor) -> t.Tensor:
    """Parameterize a diagonal continuous-time transition with negative entries."""

    return -t.exp(A_log.float())


def discretize_scalar_ssm_exact(
    A: t.Tensor,
    B: t.Tensor,
    delta: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Exact zero-order-hold discretization for dh/dt = A h + B u."""

    if bool((A == 0).any()):
        raise ValueError("A must be nonzero for this closed form.")
    a_bar = t.exp(delta * A)
    b_bar = t.expm1(delta * A) / A * B
    return a_bar, b_bar


if MAIN:
    tests.test_continuous_discretization_exact(stable_continuous_A, discretize_scalar_ssm_exact)

# %%

if MAIN:
    A = stable_continuous_A(t.log(t.tensor(2.0)))
    a_half, b_half = discretize_scalar_ssm_exact(A, t.tensor(3.0), t.tensor(0.5))
    a_double, _ = discretize_scalar_ssm_exact(A, t.tensor(3.0), t.tensor(1.0))
    print(f"A = {A.item():+.1f}: with delta = 0.5, a_bar = {a_half.item():.4f} and b_bar = {b_half.item():.4f}; with delta = 1, a_bar = {a_double.item():.4f}")

# %%

def sequential_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Apply h_t = a_t * h_(t-1) + b_t from left to right."""

    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("a and b must have the same shape with sequence on axis 1.")
    state = t.zeros_like(b[:, 0]) if initial_state is None else initial_state.to(b)
    states = []
    for position in range(a.shape[1]):
        state = a[:, position] * state + b[:, position]
        states.append(state)
    return t.stack(states, dim=1)


if MAIN:
    tests.test_sequential_affine_scan_manual(sequential_affine_scan)

# %%

def compose_affine_updates(
    a_left: t.Tensor,
    b_left: t.Tensor,
    a_right: t.Tensor,
    b_right: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Compose the right affine update after the left affine update."""

    return a_right * a_left, a_right * b_left + b_right


def parallel_affine_scan(
    a: t.Tensor,
    b: t.Tensor,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """Inclusive Hillis-Steele scan over affine recurrence updates."""

    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("a and b must have the same shape with sequence on axis 1.")
    a_prefix, b_prefix = a.clone(), b.clone()
    offset = 1
    while offset < a.shape[1]:
        old_a, old_b = a_prefix, b_prefix
        next_a, next_b = old_a.clone(), old_b.clone()
        next_a[:, offset:], next_b[:, offset:] = compose_affine_updates(
            old_a[:, :-offset],
            old_b[:, :-offset],
            old_a[:, offset:],
            old_b[:, offset:],
        )
        a_prefix, b_prefix = next_a, next_b
        offset *= 2
    state0 = t.zeros_like(b[:, 0]) if initial_state is None else initial_state.to(b)
    return a_prefix * state0[:, None] + b_prefix


if MAIN:
    tests.test_compose_affine_updates(compose_affine_updates)
if MAIN:
    tests.test_parallel_affine_scan_parity(sequential_affine_scan, parallel_affine_scan)
if MAIN:
    tests.test_parallel_scan_gradients(parallel_affine_scan)

# %%

def causal_depthwise_conv1d(
    x: t.Tensor,
    weight: t.Tensor,
    bias: t.Tensor | None = None,
) -> t.Tensor:
    """Depthwise causal cross-correlation for x shaped (batch, seq, channels)."""

    if weight.ndim != 3 or weight.shape[1] != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must have shape (channels, 1, kernel).")
    seq_len = x.shape[1]
    y = F.conv1d(
        x.transpose(1, 2),
        weight,
        bias,
        padding=weight.shape[-1] - 1,
        groups=x.shape[-1],
    )[..., :seq_len]
    return y.transpose(1, 2)


if MAIN:
    tests.test_causal_depthwise_conv_manual_and_no_future(causal_depthwise_conv1d)

# %%

def project_selective_parameters(
    x: t.Tensor,
    x_proj: nn.Linear,
    dt_proj: nn.Linear,
    d_state: int,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Project each token into positive delta_t and input-dependent B_t, C_t."""

    parameters = x_proj(x)
    dt_raw, B, C = t.split(
        parameters,
        [dt_proj.in_features, d_state, d_state],
        dim=-1,
    )
    delta = F.softplus(dt_proj(dt_raw))
    return delta, B, C


if MAIN:
    tests.test_project_selective_parameters_is_input_dependent(project_selective_parameters)

# %%

def _expand_bc(param: t.Tensor, d_inner: int) -> t.Tensor:
    if param.ndim == 3:
        return param[:, :, None, :].expand(-1, -1, d_inner, -1)
    if param.ndim == 4 and param.shape[2] == d_inner:
        return param
    raise ValueError(
        "B/C must have shape (batch, seq, d_state) or "
        "(batch, seq, d_inner, d_state)."
    )


def discretize_selective_scan(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Build Mamba recurrence coefficients a_t and deltaB_t u_t."""

    if u.shape != delta.shape:
        raise ValueError("u and delta must both have shape (batch, seq, d_inner).")
    if A_log.ndim != 2 or A_log.shape[0] != u.shape[-1]:
        raise ValueError("A_log must have shape (d_inner, d_state).")
    A = stable_continuous_A(A_log).to(device=u.device)
    delta_f = delta.float()
    B_f = _expand_bc(B.float().to(u.device), u.shape[-1])
    a = t.exp(delta_f.unsqueeze(-1) * A[None, None])
    delta_B = delta_f.unsqueeze(-1) * B_f
    b = delta_B * u.float().unsqueeze(-1)
    return a, b


def selective_scan_recurrent(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Readable sequential selective scan used as the semantic reference."""

    a, b = discretize_selective_scan(u, delta, A_log, B)
    state = (
        t.zeros(a.shape[0], a.shape[2], a.shape[3], device=u.device, dtype=t.float32)
        if initial_state is None
        else initial_state.float().to(u.device)
    )
    C_f = C.float().to(u.device)
    outputs = []
    for position in range(u.shape[1]):
        state = a[:, position] * state + b[:, position]
        if C_f.ndim == 3:
            read = t.matmul(
                state.to(u.dtype),
                C_f[:, position].to(u.dtype).unsqueeze(-1),
            ).squeeze(-1)
        else:
            read = (
                state.to(u.dtype) * C_f[:, position].to(u.dtype)
            ).sum(dim=-1)
        outputs.append(read)
    y = t.stack(outputs, dim=1)
    if D is not None:
        y = y + u * D.to(device=u.device, dtype=u.dtype)
    if z is not None:
        y = y * F.silu(z)
    return (y, state) if return_last_state else y


if MAIN:
    tests.test_selective_discretization_shapes_and_stability(discretize_selective_scan)
if MAIN:
    tests.test_selective_scan_single_step_manual(selective_scan_recurrent)
if MAIN:
    tests.test_selective_parameters_literal(project_selective_parameters, discretize_selective_scan, _expand_bc)

# %%

def selective_scan_parallel(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    *,
    return_last_state: bool = False,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Associative selective scan with the same ordered affine transforms."""

    a, b = discretize_selective_scan(u, delta, A_log, B)
    states = parallel_affine_scan(a, b, initial_state)
    C_f = _expand_bc(C.float().to(u.device), u.shape[-1])
    y = (states.to(u.dtype) * C_f.to(u.dtype)).sum(dim=-1)
    if D is not None:
        y = y + u * D.to(device=u.device, dtype=u.dtype)
    if z is not None:
        y = y * F.silu(z)
    return (y, states[:, -1]) if return_last_state else y


if MAIN:
    tests.test_recurrent_parallel_selective_scan_parity(selective_scan_recurrent, selective_scan_parallel)

# %%

@dataclass(frozen=True)
class MambaConfig:
    vocab_size: int = 32_000
    d_model: int = 768
    d_inner: int = 1_536
    d_state: int = 16
    d_conv: int = 4
    dt_rank: int = 48
    num_layers: int = 24
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    residual_in_fp32: bool = True
    use_bias: bool = False
    use_conv_bias: bool = True

    @classmethod
    def from_hf_config(cls, config: Any) -> "MambaConfig":
        return cls(
            vocab_size=int(config.vocab_size),
            d_model=int(config.hidden_size),
            d_inner=int(config.intermediate_size),
            d_state=int(config.state_size),
            d_conv=int(config.conv_kernel),
            dt_rank=int(config.time_step_rank),
            num_layers=int(config.num_hidden_layers),
            rms_norm_eps=float(config.layer_norm_epsilon),
            tie_word_embeddings=bool(config.tie_word_embeddings),
            residual_in_fp32=bool(config.residual_in_fp32),
            use_bias=bool(config.use_bias),
            use_conv_bias=bool(config.use_conv_bias),
        )


@dataclass(frozen=True)
class MambaInferenceState:
    conv_state: t.Tensor
    ssm_state: t.Tensor


@dataclass(frozen=True)
class MambaCausalLMOutput:
    logits: t.Tensor
    states: tuple[MambaInferenceState, ...] | None = None
    hidden_states: tuple[t.Tensor, ...] | None = None

# %%

class MambaRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(d_model))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        normalized = x.float() * t.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(dtype)


class MambaMixerFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.use_bias)
        self.conv1d = nn.Conv1d(
            config.d_inner, config.d_inner, config.d_conv,
            groups=config.d_inner, padding=config.d_conv - 1,
            bias=config.use_conv_bias,
        )
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)
        A = t.arange(1, config.d_state + 1, dtype=t.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(t.log(A))
        self.D = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.use_bias)

    def initial_state(self, batch, device, dtype):
        return MambaInferenceState(
            t.zeros(batch, self.config.d_inner, self.config.d_conv, device=device, dtype=dtype),
            t.zeros(batch, self.config.d_inner, self.config.d_state, device=device, dtype=t.float32),
        )

    def _full_conv_state(self, x):
        channels = x.transpose(1, 2)
        if channels.shape[-1] < self.config.d_conv:
            channels = F.pad(channels, (self.config.d_conv - channels.shape[-1], 0))
        return channels[..., -self.config.d_conv:].contiguous()

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        if inference_state is not None and hidden_states.shape[1] == 1:
            return self.step(hidden_states, inference_state)
        x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
        x_conv = F.silu(causal_depthwise_conv1d(x, self.conv1d.weight, self.conv1d.bias))
        delta, B, C = project_selective_parameters(x_conv, self.x_proj, self.dt_proj, self.config.d_state)
        y, last_state = selective_scan_recurrent(
            x_conv, delta, self.A_log, B, C, self.D, gate,
            None if inference_state is None else inference_state.ssm_state,
            return_last_state=True,
        )
        state = MambaInferenceState(self._full_conv_state(x), last_state) if use_cache else None
        return self.out_proj(y), state

    def step(self, hidden_states, inference_state):
        raise NotImplementedError("Implement this in the next exercise.")


class MambaBlockFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.norm = MambaRMSNorm(config.d_model, config.rms_norm_eps)
        self.mixer = MambaMixerFromScratch(config)

    def forward(self, hidden_states, *, inference_state=None, use_cache=False):
        residual = hidden_states.float() if self.config.residual_in_fp32 else hidden_states
        normalized = self.norm(hidden_states.to(self.norm.weight.dtype))
        mixed, state = self.mixer(normalized, inference_state=inference_state, use_cache=use_cache)
        return residual + mixed, state


if MAIN:
    tests.test_mamba_block_has_norm_residual_and_gate(MambaBlockFromScratch)
if MAIN:
    tests.test_rms_norm_literal(MambaRMSNorm)
    tests.test_mixer_literal_oracle(MambaMixerFromScratch, MambaConfig)
    tests.test_mixer_cache_storage(MambaMixerFromScratch, MambaConfig)

# %%

def mamba_recurrent_step(self, hidden_states, inference_state):
    if hidden_states.shape[1] != 1:
        raise ValueError("step expects exactly one token")
    x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
    conv_state = t.roll(inference_state.conv_state, shifts=-1, dims=-1)
    conv_state[..., -1] = x[:, 0]
    x_conv = (conv_state * self.conv1d.weight[:, 0][None]).sum(dim=-1)
    if self.conv1d.bias is not None:
        x_conv = x_conv + self.conv1d.bias
    x_conv = F.silu(x_conv).unsqueeze(1)
    delta, B, C = project_selective_parameters(x_conv, self.x_proj, self.dt_proj, self.config.d_state)
    y, ssm_state = selective_scan_recurrent(
        x_conv, delta, self.A_log, B, C, self.D, gate,
        inference_state.ssm_state, return_last_state=True,
    )
    return self.out_proj(y), MambaInferenceState(conv_state, ssm_state)


MambaMixerFromScratch.step = mamba_recurrent_step


if MAIN:
    tests.test_mamba_block_recurrent_step_parity(MambaBlockFromScratch)

# %%

class MambaModelFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [MambaBlockFromScratch(config) for _ in range(config.num_layers)]
        )
        self.norm_f = MambaRMSNorm(config.d_model, config.rms_norm_eps)

    def initial_states(
        self,
        batch: int,
        device: t.device,
        dtype: t.dtype,
    ) -> tuple[MambaInferenceState, ...]:
        return tuple(layer.mixer.initial_state(batch, device, dtype) for layer in self.layers)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> tuple[
        t.Tensor,
        tuple[MambaInferenceState, ...] | None,
        tuple[t.Tensor, ...] | None,
    ]:
        hidden = self.embeddings(input_ids)
        if states is None and input_ids.shape[1] == 1 and use_cache:
            states = self.initial_states(input_ids.shape[0], input_ids.device, hidden.dtype)
        next_states = [] if use_cache else None
        hidden_trace = [] if output_hidden_states else None
        for index, layer in enumerate(self.layers):
            hidden, next_state = layer(
                hidden,
                inference_state=None if states is None else states[index],
                use_cache=use_cache,
            )
            if next_states is not None:
                if next_state is None:
                    raise RuntimeError("use_cache=True requires every block to return state.")
                next_states.append(next_state)
            if hidden_trace is not None:
                hidden_trace.append(hidden)
        hidden = self.norm_f(hidden)
        if hidden_trace is not None:
            hidden_trace.append(hidden)
        return (
            hidden,
            None if next_states is None else tuple(next_states),
            None if hidden_trace is None else tuple(hidden_trace),
        )


class MambaForCausalLMFromScratch(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.backbone = MambaModelFromScratch(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embeddings.weight

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> MambaCausalLMOutput:
        hidden, next_states, hidden_trace = self.backbone(
            input_ids,
            states=states,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )
        return MambaCausalLMOutput(
            self.lm_head(hidden).float(),
            next_states,
            hidden_trace,
        )

    @t.inference_mode()
    def greedy_generate(self, input_ids: t.Tensor, max_new_tokens: int) -> t.Tensor:
        generated = input_ids
        states = None
        next_input = input_ids
        for _ in range(max_new_tokens):
            output = self(next_input, states=states, use_cache=True)
            states = output.states
            next_input = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = t.cat([generated, next_input], dim=-1)
        return generated


if MAIN:
    tests.test_tiny_stacked_mamba_lm_and_cache(MambaForCausalLMFromScratch)

# %%

if MAIN:
    tiny = MambaForCausalLMFromScratch(MambaConfig(vocab_size=31, d_model=12, d_inner=16, d_state=4, d_conv=3, dt_rank=4, num_layers=2)).eval()
    for n_tokens in (5, 500):
        prompt = t.randint(0, 31, (1, n_tokens))
        with t.no_grad():
            cache = tiny(prompt, use_cache=True).states
        count = sum(s.conv_state.numel() + s.ssm_state.numel() for s in cache)
        print(f"{n_tokens:3d} tokens read: the cache holds {count} numbers")

# %%

def hf_to_local_key(hf_key: str) -> str:
    """Map one public Transformers Mamba key to the from-scratch module tree."""

    if hf_key in {"backbone.embeddings.weight", "backbone.norm_f.weight", "lm_head.weight"}:
        return hf_key
    if hf_key.startswith("backbone.layers."):
        return hf_key
    raise KeyError(f"Unexpected Mamba checkpoint key: {hf_key}")


def load_hf_mamba_weights(
    local_model: MambaForCausalLMFromScratch,
    hf_state_dict: dict[str, t.Tensor],
) -> dict[str, Any]:
    """Copy every checkpoint tensor through a visible one-key-at-a-time mapping."""

    mapped = {hf_to_local_key(key): value for key, value in hf_state_dict.items()}
    incompatible = local_model.load_state_dict(mapped, strict=True)
    return {
        "mapped_tensor_count": len(mapped),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def load_pinned_mamba_130m_cpu(
) -> tuple[Any, MambaForCausalLMFromScratch, dict[str, Any]]:
    """Download (once) the pinned 130M reference and build its weight-mapped local twin, both on CPU."""

    from transformers import MambaForCausalLM

    from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

    # Transformers sends Mamba's ops to the CUDA-only causal-conv1d and mamba-ssm kernels
    # whenever they are installed. Route CPU tensors to its own PyTorch implementation.
    route_cpu_mamba_ops_to_torch()
    official = MambaForCausalLM.from_pretrained(
        REAL_MAMBA_MODEL_ID,
        revision=REAL_MAMBA_REVISION,
        dtype=t.float32,
    ).cpu().eval()
    local = MambaForCausalLMFromScratch(
        MambaConfig.from_hf_config(official.config)
    ).cpu().eval()
    mapping = load_hf_mamba_weights(local, official.state_dict())
    return official, local, mapping


@t.inference_mode()
def pinned_mamba_cpu_parity() -> dict[str, Any]:
    """Check every hidden state, final logits, cache behavior, and greedy tokens."""

    official, local, mapping = load_pinned_mamba_130m_cpu()
    input_ids = t.tensor([[10, 314, 2718, 11]], dtype=t.long)
    official_out = official(
        input_ids,
        attention_mask=t.ones_like(input_ids),
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    local_out = local(input_ids, output_hidden_states=True, use_cache=False)
    if local_out.hidden_states is None or official_out.hidden_states is None:
        raise RuntimeError("Both implementations must return hidden-state traces.")
    hidden_diffs = [
        (left.float() - right.float()).abs().max().item()
        for left, right in zip(
            local_out.hidden_states,
            official_out.hidden_states,
            strict=True,
        )
    ]
    hidden_mean_diffs = [
        (left.float() - right.float()).abs().mean().item()
        for left, right in zip(
            local_out.hidden_states,
            official_out.hidden_states,
            strict=True,
        )
    ]
    logits_diff = (local_out.logits - official_out.logits.float()).abs().max().item()
    logits_mean_diff = (
        local_out.logits - official_out.logits.float()
    ).abs().mean().item()
    logits_top1_agreement = (
        local_out.logits.argmax(dim=-1)
        == official_out.logits.argmax(dim=-1)
    ).float().mean().item()

    states = None
    cached_logits = []
    for position in range(input_ids.shape[1]):
        step = local(
            input_ids[:, position : position + 1],
            states=states,
            use_cache=True,
        )
        states = step.states
        cached_logits.append(step.logits)
    cache_diff = (
        local_out.logits - t.cat(cached_logits, dim=1)
    ).abs().max().item()

    local_tokens = local.greedy_generate(input_ids, max_new_tokens=3)
    official_tokens = official.generate(
        input_ids,
        attention_mask=t.ones_like(input_ids),
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=0,
    )
    result = {
        **mapping,
        "model_id": REAL_MAMBA_MODEL_ID,
        "revision": REAL_MAMBA_REVISION,
        "hidden_state_count": len(hidden_diffs),
        "hidden_max_abs_diff": max(hidden_diffs),
        "hidden_max_mean_abs_diff": max(hidden_mean_diffs),
        "hidden_worst_layer": hidden_diffs.index(max(hidden_diffs)),
        "logits_max_abs_diff": logits_diff,
        "logits_mean_abs_diff": logits_mean_diff,
        "logits_top1_agreement": logits_top1_agreement,
        "cache_max_abs_diff": cache_diff,
        "greedy_tokens_match": bool(t.equal(local_tokens, official_tokens)),
        "generated_tokens": local_tokens[0].tolist(),
    }
    del official, local
    return result


if MAIN:
    tests.test_weight_mapping_without_checkpoint(hf_to_local_key, load_hf_mamba_weights)
    tests.test_parity_assembly_without_checkpoint(pinned_mamba_cpu_parity)

# %%

if MAIN:
    parity_start = time.perf_counter()
    parity_report = pinned_mamba_cpu_parity()
    tests.test_pinned_mamba_130m_weight_and_output_parity(lambda: parity_report)
    print(f"Mapped tensors:       {parity_report['mapped_tensor_count']}")
    print(f"Hidden max |diff|:    {parity_report['hidden_max_abs_diff']:.3e} (worst at hidden state {parity_report['hidden_worst_layer']})")
    print(f"Hidden mean |diff|:   {parity_report['hidden_max_mean_abs_diff']:.3e}")
    print(f"Logits max |diff|:    {parity_report['logits_max_abs_diff']:.3e}")
    print(f"Logits mean |diff|:   {parity_report['logits_mean_abs_diff']:.3e}")
    print(f"Logits top-1 agree:   {parity_report['logits_top1_agreement']:.3f}")
    print(f"Cache max |diff|:     {parity_report['cache_max_abs_diff']:.3e}")
    print(f"Greedy tokens match:  {parity_report['greedy_tokens_match']}")
    gc.collect()

# %%

EVENT_HOLD, EVENT_WRITE, EVENT_READ, EVENT_ERASE = 0, 1, 2, 3


@dataclass(frozen=True)
class MemoryBenchmarkResult:
    distances: t.Tensor
    selective_error: t.Tensor
    attention_error: t.Tensor
    convolution_error: t.Tensor
    trace_labels: tuple[str, ...]
    trace_state: t.Tensor
    conv_kernel: int


def build_event_coefficients(event_ids: t.Tensor, values: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """The exact gates (a, b, c) for WRITE/HOLD/READ/ERASE events: a=0 on WRITE and ERASE, b=value on WRITE, c=1 on READ."""
    a = t.ones((*values.shape, 1), dtype=values.dtype, device=values.device)
    b, c = t.zeros_like(a), t.zeros_like(a)
    write = event_ids.eq(EVENT_WRITE)
    read = event_ids.eq(EVENT_READ)
    erase = event_ids.eq(EVENT_ERASE)
    a[..., 0][write | erase] = 0
    b[..., 0][write] = values[write]
    c[..., 0][read] = 1
    return a, b, c


def selective_readout(states: t.Tensor, c: t.Tensor) -> t.Tensor:
    """What the READ events see: the state weighted by c."""
    return (states * c).sum(dim=-1)


def causal_attention_memory(event_ids: t.Tensor, values: t.Tensor, read_position: int, logit_gap: float = 30.0) -> t.Tensor:
    """One causal attention head whose query gives every earlier WRITE token a score `logit_gap` above every other token."""
    positions = t.arange(event_ids.shape[1], device=event_ids.device)
    scores = t.full(event_ids.shape, -logit_gap, dtype=values.dtype, device=values.device)
    scores[event_ids.eq(EVENT_WRITE)] = logit_gap
    scores[:, positions > read_position] = -t.inf
    weights = scores.softmax(dim=-1)
    write_values = t.where(event_ids.eq(EVENT_WRITE), values, t.zeros_like(values))
    return (weights * write_values).sum(dim=-1)


def finite_causal_conv_memory(event_ids: t.Tensor, values: t.Tensor, kernel_size: int) -> t.Tensor:
    """Pass the WRITE values through a depthwise causal convolution of width `kernel_size` (your Part 2 function, all-ones kernel)."""
    impulses = t.where(event_ids.eq(EVENT_WRITE), values, t.zeros_like(values)).unsqueeze(-1)
    weight = t.ones(1, 1, kernel_size, dtype=values.dtype, device=values.device)
    return causal_depthwise_conv1d(impulses, weight)[..., 0]

# %%

def intervene_on_state(
    a: t.Tensor,
    b: t.Tensor,
    position: int,
    replacement: t.Tensor | float = 0.0,
    initial_state: t.Tensor | None = None,
) -> t.Tensor:
    """States of the recurrence when the state at `position` is replaced by `replacement`."""

    if not 0 <= position < a.shape[1]:
        raise IndexError("position is outside the sequence.")
    prefix = sequential_affine_scan(a[:, : position + 1], b[:, : position + 1], initial_state)
    state = t.broadcast_to(t.as_tensor(replacement, dtype=b.dtype, device=b.device), prefix[:, -1].shape).clone()
    prefix = prefix.clone()
    prefix[:, -1] = state
    suffix = []
    for index in range(position + 1, a.shape[1]):
        state = a[:, index] * state + b[:, index]
        suffix.append(state)
    return prefix if not suffix else t.cat([prefix, t.stack(suffix, dim=1)], dim=1)


if MAIN:
    tests.test_state_intervention_is_causal(intervene_on_state)
    tests.test_event_controls_literal(
        build_event_coefficients, selective_readout, intervene_on_state, causal_attention_memory, finite_causal_conv_memory
    )

# %%

def run_memory_delay_benchmark(
    distances: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    conv_kernel: int = 8,
    values: tuple[float, ...] = (-1.25, -0.5, 0.75, 1.5),
) -> MemoryBenchmarkResult:
    """For each distance, write each value once, hold for `distance` tokens, read, and report each mechanism's mean absolute error."""
    selective_error, attention_error, convolution_error = [], [], []
    trace_labels: tuple[str, ...] = ()
    trace_state = t.empty(0)
    for distance in distances:
        method_outputs: list[list[t.Tensor]] = [[], [], []]
        for value in values:
            event_ids = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]])
            inputs = t.zeros_like(event_ids, dtype=t.float64)
            inputs[0, 0] = value
            a, b, c = build_event_coefficients(event_ids, inputs)
            states = sequential_affine_scan(a, b)
            method_outputs[0].append(selective_readout(states, c)[0, -1])
            method_outputs[1].append(causal_attention_memory(event_ids, inputs, distance)[0])
            method_outputs[2].append(finite_causal_conv_memory(event_ids, inputs, conv_kernel)[0, -1])
            if distance == max(distances) and value == values[-1]:
                trace_labels = tuple([f"WRITE {value:+.2f}"] + ["hold"] * (distance - 1) + ["READ"])
                trace_state = states[0, :, 0]
        target = t.tensor(values, dtype=t.float64)
        selective_error.append((t.stack(method_outputs[0]) - target).abs().mean())
        attention_error.append((t.stack(method_outputs[1]) - target).abs().mean())
        convolution_error.append((t.stack(method_outputs[2]) - target).abs().mean())
    return MemoryBenchmarkResult(
        distances=t.tensor(distances),
        selective_error=t.stack(selective_error),
        attention_error=t.stack(attention_error),
        convolution_error=t.stack(convolution_error),
        trace_labels=trace_labels,
        trace_state=trace_state,
        conv_kernel=conv_kernel,
    )


if MAIN:
    tests.test_delay_benchmark_literal(run_memory_delay_benchmark)

# %%

if MAIN:
    benchmark = run_memory_delay_benchmark()
    tests.test_selective_memory_signature_has_transformer_and_conv_controls(lambda: benchmark)
    
    value, distance = 1.5, int(benchmark.distances[-1])
    events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]])
    inputs = t.zeros_like(events, dtype=t.float64)
    inputs[0, 0] = value
    a, b, c = build_event_coefficients(events, inputs)
    reads = {
        "selective": selective_readout(sequential_affine_scan(a, b), c)[0, -1].item(),
        "state erased after WRITE": selective_readout(intervene_on_state(a, b, 0), c)[0, -1].item(),
        "attention": causal_attention_memory(events, inputs, distance)[0].item(),
        f"conv, K={benchmark.conv_kernel}": finite_causal_conv_memory(events, inputs, benchmark.conv_kernel)[0, -1].item(),
    }
    print(f"Selective max error:             {benchmark.selective_error.max().item():.3f}")
    print(f"Causal-attention max error:      {benchmark.attention_error.max().item():.3f}")
    print(f"K=8 conv error by distance:      {dict(zip(benchmark.distances.tolist(), [round(x, 3) for x in benchmark.convolution_error.tolist()]))}")
    print(f"Reads at distance {distance} of a written {value}: " + ", ".join(f"{k} {v:.3f}" for k, v in reads.items()))
    utils.plot_memory_organism(benchmark, reads, target=value)

# %%

if MAIN:
    # Try a longer horizon, a wider convolution, and (in causal_attention_memory) a weaker score gap.
    PLAY_DISTANCES = (1, 4, 8, 16, 32, 64)
    PLAY_CONV_KERNEL = 16
    play = run_memory_delay_benchmark(PLAY_DISTANCES, conv_kernel=PLAY_CONV_KERNEL)
    utils.plot_memory_errors(play, title_prefix="Try it: ")

# %%

if MAIN:
    PLAY_WRITE_VALUE = 1.0
    PLAY_CONV_KERNEL = 2
    PLAY_ABLATE_POSITION = 1
    play_events = t.tensor([[EVENT_WRITE, EVENT_HOLD, EVENT_READ, EVENT_HOLD, EVENT_ERASE, EVENT_HOLD, EVENT_READ]])
    play_values = t.tensor([[PLAY_WRITE_VALUE, 9.0, 0.0, -8.0, 7.0, 6.0, 0.0]], dtype=t.float64)
    play_a, play_b, play_c = build_event_coefficients(play_events, play_values)
    play_states = sequential_affine_scan(play_a, play_b)
    play_intervened = intervene_on_state(play_a, play_b, PLAY_ABLATE_POSITION)
    play_reads = selective_readout(play_states, play_c)
    play_ablated = selective_readout(play_intervened, play_c)
    play_conv = finite_causal_conv_memory(play_events, play_values, PLAY_CONV_KERNEL)
    play_positions = [2, 6]
    play_attention = t.stack([causal_attention_memory(play_events, play_values, position)[0] for position in play_positions])
    print("state trace:        ", play_states.flatten().tolist())
    print("selective READs:    ", play_reads[0, play_positions].tolist())
    print("intervened READs:   ", play_ablated[0, play_positions].tolist())
    print("convolution READs:  ", play_conv[0, play_positions].tolist())
    print("attention READs:    ", play_attention.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].step(range(7), play_states.flatten().numpy(), where="post", label="selective state")
    axes[0].step(range(7), play_intervened.flatten().numpy(), where="post", linestyle="--", label="state intervention")
    axes[0].set(xticks=range(7), xlabel="event position (WRITE, HOLD, READ, HOLD, ERASE, HOLD, READ)", ylabel="state value", title="Hold, intervention and erase")
    axes[0].legend(fontsize=8)
    for name, read, offset in [("selective", play_reads[0, play_positions], -0.3), ("intervened", play_ablated[0, play_positions], -0.1), ("finite conv", play_conv[0, play_positions], 0.1), ("WRITE-key attention", play_attention, 0.3)]:
        axes[1].bar(t.arange(2).numpy() + offset, read.numpy(), width=0.2, label=name)
    axes[1].set(xticks=[0, 1], xticklabels=["before ERASE", "after ERASE"], xlabel="READ", ylabel="read value", title="A control can retain stale memory")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    real_official, real_model, _ = load_pinned_mamba_130m_cpu()
    del real_official
    real_model = real_model.to(device).eval().requires_grad_(False)
    tokenizer = utils.load_mamba_tokenizer(REAL_MAMBA_MODEL_ID, REAL_MAMBA_REVISION)
    texts = utils.load_pile_texts()
    print(f"Mamba-130M from scratch on {device}: {sum(p.numel() for p in real_model.parameters()) / 1e6:.0f}M parameters, {len(tokenizer)} tokens in the vocabulary")

# %%

@t.no_grad()
def delta_per_token(model: MambaForCausalLMFromScratch, tokens: t.Tensor, layers) -> t.Tensor:
    """Mean over channels of softplus(dt_proj output) at every token, for each layer in `layers`: shape (len(layers), batch, seq)."""
    recorded = {}
    hooks = [
        model.backbone.layers[layer].mixer.dt_proj.register_forward_hook(
            lambda module, args, output, layer=layer: recorded.__setitem__(layer, output)
        )
        for layer in layers
    ]
    try:
        model(tokens)
    finally:
        for hook in hooks:
            hook.remove()
    return t.stack([F.softplus(recorded[layer]).mean(dim=-1) for layer in layers])


if MAIN:
    tests.test_delta_per_token(delta_per_token)

# %%

if MAIN:
    def class_deltas(sample: t.Tensor):
        """Relative Δ per token class for a [document, token] sample: each layer's Δ over its own average (token 0 left out)."""
        delta = t.cat([delta_per_token(real_model, sample[i : i + 64], range(24)).cpu() for i in range(0, len(sample), 64)], dim=1)  # [layer, document, token]
        layer_average = delta[:, :, 1:].mean(dim=(1, 2), keepdim=True)
        relative = delta / layer_average
        pieces = [[tokenizer.decode([i]) for i in document] for document in sample.tolist()]
        labels = t.tensor([[utils.CLASSES.index(c) if (c := utils.token_class(p)) in utils.CLASSES else -1 for p in document] for document in pieces])
        usable = t.ones_like(labels, dtype=t.bool)
        usable[:, 0] = False
        by_class = {name: relative[:, (labels == i) & usable].mean().item() for i, name in enumerate(utils.CLASSES)}
        return by_class, relative, labels, usable, delta, layer_average
    
    
    sample = utils.pile_token_sample(tokenizer, texts, n_docs=192, seq_len=128).to(device)
    relative_by_class, relative, labels, usable, delta, layer_average = class_deltas(sample)
    token_counts = {name: int(((labels == i) & usable).sum()) for i, name in enumerate(utils.CLASSES)}
    
    generator = t.Generator().manual_seed(0)
    flat, flat_labels = relative[:, usable], labels[usable]
    shuffled_means = []
    for _ in range(200):
        shuffled = flat_labels[t.randperm(len(flat_labels), generator=generator)]
        shuffled_means += [flat[:, shuffled == i].mean().item() for i in range(len(utils.CLASSES))]
    null_low, null_high = np.percentile(shuffled_means, [5, 95])
    
    print(f"{'class':14s} {'tokens':>6s}  relative delta")
    for name in utils.CLASSES:
        print(f"{name:14s} {token_counts[name]:6d}  {relative_by_class[name]:.3f}")
    print(f"shuffled class labels: 5th to 95th percentile {null_low:.3f} to {null_high:.3f}")
    print(f"token 0 (no beginning-of-text token): delta is {(delta[:, :, 0].mean() / layer_average.mean()).item():.1f} times an average token's")
    utils.plot_class_deltas(relative_by_class, null_low, null_high)

# %%

if MAIN:
    PROMPT = "The meeting is at 10:30 on 14 March.\nBring the report, the slides and a pen."
    prompt_ids = t.tensor([tokenizer(PROMPT)["input_ids"]]).to(device)
    prompt_delta = delta_per_token(real_model, prompt_ids, range(24))[:, 0].cpu()
    prompt_relative = prompt_delta / layer_average[:, 0]
    utils.plot_delta_heatmap(prompt_relative, [tokenizer.decode([i]) for i in prompt_ids[0].tolist()], "Δ per token and layer, relative to each layer's average")

# %%

def associative_recall_accuracy(last_logits: t.Tensor, answers: t.Tensor, candidates: t.Tensor) -> tuple[float, float]:
    """The fraction of prompts whose answer has rank 0 among the candidates, and the mean rank (0 is best)."""
    candidate_logits = last_logits[:, candidates]
    answer_logits = last_logits.gather(1, answers[:, None])
    rank = (candidate_logits > answer_logits).sum(dim=1)
    return (rank == 0).float().mean().item(), rank.float().mean().item()


if MAIN:
    tests.test_associative_recall_accuracy(associative_recall_accuracy)

# %%

@t.no_grad()
def ablate_ssm_state(model: MambaForCausalLMFromScratch, tokens: t.Tensor, layers, positions) -> t.Tensor:
    """Last-token logits when the SSM state of each layer in `layers` is zeroed just before each index in `positions` is read."""
    states = None
    for position in range(tokens.shape[1]):
        if states is not None and position in positions:
            states = tuple(replace(s, ssm_state=t.zeros_like(s.ssm_state)) if i in layers else s for i, s in enumerate(states))
        out = model(tokens[:, position : position + 1], states=states, use_cache=True)
        states = out.states
    return out.logits[:, -1]


if MAIN:
    tests.test_ablate_ssm_state(ablate_ssm_state)

# %%

if MAIN:
    N_PROMPTS, N_BEFORE = 200, 4
    PAIRS_AFTER = (2, 6, 14, 30, 62)  # key-digit pairs between the pair we ask about and the question
    DISTANCES = [3 * n + 2 for n in PAIRS_AFTER]  # tokens from the digit to the question
    PAIR_START = 3 * N_BEFORE  # index of the first token of the pair we ask about
    digit_tokens = utils.digit_ids(tokenizer)
    everywhere = range(10**6)
    
    conditions = {
        "intact": ((), ()),
        "after": (range(24), (PAIR_START + 3,)),  # before the first token after the pair
        "before": (range(24), (PAIR_START,)),
        "reset": (range(24), everywhere),
    }
    
    
    def recall(layers, positions, pairs_after: int, seed: int = 0, n_prompts: int = N_PROMPTS, chunk: int = 100) -> float:
        prompts, answers = utils.make_recall_prompts(tokenizer, n_prompts, N_BEFORE, pairs_after, seed)
        logits = [ablate_ssm_state(real_model, prompts[i : i + chunk].to(device), layers, positions).float().cpu() for i in range(0, n_prompts, chunk)]
        return associative_recall_accuracy(t.cat(logits), answers, digit_tokens)[0]
    
    
    sweep_start = time.perf_counter()
    results = {name: [recall(*condition, n) for n in PAIRS_AFTER] for name, condition in conditions.items()}
    print(f"Recall of the digit (rank 0 among ten; chance 0.10), {N_PROMPTS} prompts per cell, ±{utils.binomial_halfwidth(0.4, N_PROMPTS):.2f} at 95%")
    print(f"{'distance (tokens)':>20s}  " + "  ".join(f"{d:>5d}" for d in DISTANCES))
    for name, label in [("intact", "intact"), ("after", "erased after pair"), ("before", "erased before pair"), ("reset", "erased each token")]:
        print(f"{label:>20s}  " + "  ".join(f"{x:>5.2f}" for x in results[name]))
    print(f"({time.perf_counter() - sweep_start:.0f} s)")
    analytic = run_memory_delay_benchmark((1, 2, 4, 8, 16, 32, 64, 128, 192), conv_kernel=8)
    utils.plot_signature(analytic, {"distances": DISTANCES, **results}, chance=0.1, n_prompts=N_PROMPTS)

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",
        "Q4": "",  # a ranking such as "DIGIT < SPACE = PUNCT"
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
        "Q2": Interval("d", points=4),
        "Q3": Interval("d", points=4),
        "Q4": Ranking("DIGIT < CONTENT = PUNCT < SPACE"),
        "Q5": Interval("d", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    quiz_start = time.perf_counter()
    
    # Q1: a width-2 convolution on the organism: the first distance at which its read error reaches 1
    q1_distances = tuple(range(1, 17))
    q1_errors = run_memory_delay_benchmark(q1_distances, conv_kernel=2).convolution_error.tolist()
    q1 = next(d for d, e in zip(q1_distances, q1_errors) if e >= 1.0 - 1e-9)
    print(f"Q1: the width-2 convolution's error first reaches 1 at distance {q1} (errors {[round(e, 2) for e in q1_errors[:4]]} ...)")
    
    # Q2: the intact model at 124 pairs (374 tokens), twice the largest distance in the lesson, three sets of prompts
    q2_runs = [recall((), (), 124, seed=s) for s in (1, 2, 3)]
    q2 = float(np.mean(q2_runs))
    print(f"Q2: recall at 374 tokens {[round(r, 3) for r in q2_runs]}, mean {q2:.3f} (at 188 tokens in the lesson: {results['intact'][-1]:.3f})")
    
    # Q3: only layer 12's state erased after the pair, at 92 tokens, three sets of prompts
    q3_runs = [recall((12,), (PAIR_START + 3,), 30, seed=s) for s in (1, 2, 3)]
    q3_intact = [recall((), (), 30, seed=s) for s in (1, 2, 3)]
    q3 = float(np.mean(q3_runs))
    print(f"Q3: layer 12 erased {[round(r, 3) for r in q3_runs]}, mean {q3:.3f}; intact on the same prompts {[round(r, 3) for r in q3_intact]}")
    
    # Q4: relative delta of four classes, on three disjoint samples of 192 documents (the first is the lesson's own)
    CLASS_OF = {"DIGIT": "digit", "CONTENT": "content word", "PUNCT": "punctuation", "SPACE": "space"}
    q4_runs = {name: [] for name in CLASS_OF}
    for skip in (0, 192, 384):
        by_class = class_deltas(utils.pile_token_sample(tokenizer, texts, n_docs=192, seq_len=128, skip=skip).to(device))[0]
        for name, class_name in CLASS_OF.items():
            q4_runs[name].append(by_class[class_name])
    q4 = {name: float(np.mean(v)) for name, v in q4_runs.items()}
    print("Q4: relative delta " + ", ".join(f"{name} {q4[name]:.3f} {[round(x, 3) for x in q4_runs[name]]}" for name in q4))
    
    # Q5: attention with a score gap of 0.5 instead of 30, at distance 64 (analytic, so no seeds)
    q5_errors = []
    for written in (-1.25, -0.5, 0.75, 1.5):
        events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * 63 + [EVENT_READ]])
        inputs = t.zeros_like(events, dtype=t.float64)
        inputs[0, 0] = written
        q5_errors.append(abs(causal_attention_memory(events, inputs, 64, logit_gap=0.5)[0].item() - written))
    q5 = float(np.mean(q5_errors))
    print(f"Q5: attention with a score gap of 0.5, mean error at distance 64: {q5:.3f}")
    print(f"({time.perf_counter() - quiz_start:.0f} s)")
    
    utils.plot_quiz_runs([
        {"title": "Q1: width-2 convolution", "ylabel": "read error", "bars": {"distance 1": q1_errors[0], "distance 2": q1_errors[1], "distance 4": q1_errors[3]}, "highlight": ["distance 2"]},
        {"title": "Q2: recall at twice the distance", "ylabel": "recall of the digit", "ylim": (0, 0.7), "bars": {"188 tokens": results["intact"][-1], "374 tokens": q2}, "highlight": ["374 tokens"]},
        {"title": "Q3: one layer's state erased", "ylabel": "recall of the digit", "ylim": (0, 0.7), "bars": {
                "intact": float(np.mean(q3_intact)), "layer 12 erased": q3, "all layers erased": results["after"][3],
            }, "highlight": ["layer 12 erased"]},
        {"title": "Q4: relative delta by class", "ylabel": "delta over the layer average", "bars": q4, "highlight": list(q4)},
        {"title": "Q5: attention, gap 0.5", "ylabel": "mean read error at distance 64", "bars": {"gap 30": 0.0, "gap 0.5": q5}, "highlight": ["gap 0.5"]},
    ])
    
    # The written key must match what these runs produced.
    
    EDGES = {"Q1": [1.5, 2.5, 4.5, 8.5], "Q2": [0.12, 0.22, 0.30, 0.40], "Q3": [0.12, 0.22, 0.30, 0.43], "Q5": [0.1, 0.5, 0.9, 0.99]}
    measured = {"Q1": q1, "Q2": q2, "Q3": q3, "Q5": q5}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.3f} falls in interval {letter}"
    q4_key = Ranking.from_values(q4, eps=0.05).key_text
    assert quiz.questions["Q4"].key_text == q4_key, f"Q4: the key says {quiz.questions['Q4'].key_text}, but the runs give {q4_key}"
    print("The key matches the runs:", {name: quiz.questions[name].key for name in measured}, "and Q4:", q4_key)

# %%

if MAIN:
    # Floating-point associativity is mathematical, not bitwise. Find when order matters.
    def parity_error(length: int, dtype: t.dtype) -> float:
        generator = t.Generator().manual_seed(length)
        a = 0.98 + 0.019 * t.rand(1, length, 4, generator=generator, dtype=dtype)
        b = 0.1 * t.randn(1, length, 4, generator=generator, dtype=dtype)
        return (sequential_affine_scan(a, b) - parallel_affine_scan(a, b)).abs().max().item()
    
    
    for dtype in (t.float32, t.float64):
        print(dtype, {n: f"{parity_error(n, dtype):.2e}" for n in (32, 128, 512, 2048)})

# %%

if MAIN:
    def fixed_parameter_read(inputs: t.Tensor, decay: float) -> t.Tensor:
        """A state-space model whose gates cannot depend on the token: every token is written with the same decay and weight 1."""
        return sequential_affine_scan(t.full_like(inputs, decay)[..., None], inputs[..., None])[:, -1, 0]
    
    
    generator = t.Generator().manual_seed(0)
    decays = (1.0, 0.95, 0.8)
    print(f"{'distance':>8s}  {'selective':>9s}  " + "  ".join(f"fixed {d:<4}" for d in decays))
    for distance in (1, 4, 16, 64):
        inputs = t.cat([t.ones(500, 1, dtype=t.float64), t.randn(500, distance, generator=generator, dtype=t.float64)], dim=1)  # WRITE 1.0, then noise
        events = t.tensor([[EVENT_WRITE] + [EVENT_HOLD] * (distance - 1) + [EVENT_READ]]).expand(500, -1)
        a, b, c = build_event_coefficients(events, inputs)
        errors = [(selective_readout(sequential_affine_scan(a, b), c)[:, -1] - 1.0).abs().mean().item()]
        errors += [(fixed_parameter_read(inputs, decay) - 1.0).abs().mean().item() for decay in decays]
        print(f"{distance:>8d}  " + "  ".join(f"{e:>9.3f}" for e in errors))

# %%
