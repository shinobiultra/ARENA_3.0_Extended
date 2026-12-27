"""The tiny models of this lesson, supplied so that you can focus on what they remember.

`TinyMambaModel` is the Mamba you built in 5.3, with one addition: a block's `transition_map`, if set, is applied to
the multipliers of its memory before they are used. `MambaTracker` puts a classifier on top of one such block and lets
you take the block's memory out, change it, and put it back. `TransformerTracker` is the causal Transformer of 1.1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch as t
import torch.nn as nn
import torch.nn.functional as F

@dataclass(frozen=True)
class MambaConfig:
    vocab_size: int = 32000
    d_model: int = 768
    d_inner: int = 1536
    d_state: int = 16
    d_conv: int = 4
    dt_rank: int = 32
    num_layers: int = 2
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True

@dataclass(frozen=True)
class MambaInferenceState:
    conv_state: t.Tensor
    ssm_state: t.Tensor

def _expand_bc(param: t.Tensor, d_inner: int) -> t.Tensor:
    """Expand B/C parameters to shape ``(batch, seq, d_inner, d_state)``."""

    if param.ndim == 3:
        return param[:, :, None, :].expand(-1, -1, d_inner, -1)
    if param.ndim == 4:
        if param.shape[2] != d_inner:
            raise ValueError("rank-4 B/C parameter has wrong d_inner dimension.")
        return param
    raise ValueError(
        "B/C parameter must have shape (batch, seq, d_state) "
        "or (batch, seq, d_inner, d_state)."
    )

def discretize_selective_scan(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Return recurrence coefficients for a Mamba-style selective scan.

    The recurrence is ``state_t = a_t * state_{t-1} + b_t``.
    """

    if u.shape != delta.shape:
        raise ValueError("u and delta must have matching shape (batch, seq, d_inner).")
    if A_log.ndim != 2 or A_log.shape[0] != u.shape[-1]:
        raise ValueError("A_log must have shape (d_inner, d_state).")

    A = -t.exp(A_log.to(dtype=u.dtype, device=u.device))
    B_expanded = _expand_bc(B.to(device=u.device, dtype=u.dtype), d_inner=u.shape[-1])
    a = t.exp(delta.unsqueeze(-1) * A[None, None, :, :])
    b = delta.unsqueeze(-1) * u.unsqueeze(-1) * B_expanded
    return a, b

def _expand_c(C: t.Tensor, d_inner: int, dtype: t.dtype, device: t.device) -> t.Tensor:
    return _expand_bc(C.to(device=device, dtype=dtype), d_inner=d_inner)

def _readout(
    states: t.Tensor,
    u: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None,
    z: t.Tensor | None,
) -> t.Tensor:
    C_expanded = _expand_c(C, d_inner=u.shape[-1], dtype=u.dtype, device=u.device)
    y = (states * C_expanded).sum(dim=-1)
    if D is not None:
        y = y + u * D.to(device=u.device, dtype=u.dtype)
    if z is not None:
        y = y * F.silu(z)
    return y

def selective_scan_recurrent(
    u: t.Tensor,
    delta: t.Tensor,
    A_log: t.Tensor,
    B: t.Tensor,
    C: t.Tensor,
    D: t.Tensor | None = None,
    z: t.Tensor | None = None,
    initial_state: t.Tensor | None = None,
    return_last_state: bool = False,
    transition_map=None,
) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
    """Reference recurrent selective scan. `transition_map`, if given, rewrites the decay `a` first."""

    a, b = discretize_selective_scan(u, delta, A_log, B)
    if transition_map is not None:
        a = transition_map(a)
    batch, _, d_inner, d_state = a.shape
    state = (
        t.zeros(batch, d_inner, d_state, dtype=u.dtype, device=u.device)
        if initial_state is None
        else initial_state.to(device=u.device, dtype=u.dtype)
    )
    states = []
    for a_pos, b_pos in zip(a.unbind(1), b.unbind(1)):  # unbind once: slicing at every position makes the backward pass much slower
        state = a_pos * state + b_pos
        states.append(state)
    states_tensor = t.stack(states, dim=1)
    y = _readout(states_tensor, u, C, D, z)
    return (y, state) if return_last_state else y

class MambaRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(t.ones(d_model))
        self.eps = eps

    def forward(self, x: t.Tensor) -> t.Tensor:
        return x * t.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class TinyMambaBlock(nn.Module):
    """Minimal Mamba block with causal convolution and selective scan."""

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            config.d_inner,
            config.d_inner,
            kernel_size=config.d_conv,
            groups=config.d_inner,
            padding=0,
        )
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)
        A_init = t.arange(1, config.d_state + 1, dtype=t.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(t.log(A_init))
        self.D = nn.Parameter(t.ones(config.d_inner))
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)
        self.transition_map = None

    def initial_state(self, batch: int, device: t.device, dtype: t.dtype) -> MambaInferenceState:
        conv_width = max(self.config.d_conv - 1, 0)
        conv_state = t.zeros(batch, self.config.d_inner, conv_width, device=device, dtype=dtype)
        ssm_state = t.zeros(
            batch,
            self.config.d_inner,
            self.config.d_state,
            device=device,
            dtype=dtype,
        )
        return MambaInferenceState(conv_state=conv_state, ssm_state=ssm_state)

    def _causal_conv(self, x: t.Tensor) -> t.Tensor:
        """`self.conv1d` on the padded input, written as one product for each of the few shifts: much faster than 64 small convolutions."""
        width, length = self.config.d_conv, x.shape[1]
        padded = F.pad(x, (0, 0, width - 1, 0))
        shifted = [padded[:, k : k + length] * self.conv1d.weight[:, 0, k] for k in range(width)]
        return sum(shifted) + self.conv1d.bias

    def _final_conv_state(self, x: t.Tensor) -> t.Tensor:
        conv_width = self.config.d_conv - 1
        if conv_width <= 0:
            return x.new_zeros(x.shape[0], self.config.d_inner, 0)
        x_conv = x.transpose(1, 2)
        if x_conv.shape[-1] < conv_width:
            x_conv = F.pad(x_conv, (conv_width - x_conv.shape[-1], 0))
        return x_conv[:, :, -conv_width:].contiguous()

    def _scan_parameters(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
        params = self.x_proj(x)
        dt_raw, B, C = t.split(
            params,
            [self.config.dt_rank, self.config.d_state, self.config.d_state],
            dim=-1,
        )
        delta = F.softplus(self.dt_proj(dt_raw))
        return delta, B, C

    def forward(
        self,
        hidden_states: t.Tensor,
        *,
        inference_state: MambaInferenceState | None = None,
        use_cache: bool = False,
    ) -> tuple[t.Tensor, MambaInferenceState | None]:
        if inference_state is not None and hidden_states.shape[1] == 1:
            return self.step(hidden_states, inference_state)

        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        x_conv = F.silu(self._causal_conv(x))
        delta, B, C = self._scan_parameters(x_conv)

        y, ssm_state = selective_scan_recurrent(
            x_conv,
            delta,
            self.A_log,
            B,
            C,
            D=self.D,
            z=z,
            initial_state=None if inference_state is None else inference_state.ssm_state,
            return_last_state=True,
            transition_map=self.transition_map,
        )
        output = self.out_proj(y)
        if not use_cache:
            return output, None

        state = MambaInferenceState(
            conv_state=self._final_conv_state(x),
            ssm_state=ssm_state,
        )
        return output, state

    def step(
        self,
        hidden_states: t.Tensor,
        inference_state: MambaInferenceState,
    ) -> tuple[t.Tensor, MambaInferenceState]:
        if hidden_states.shape[1] != 1:
            raise ValueError("step expects a single-token sequence.")

        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        x_now = x[:, 0]

        if self.config.d_conv > 1:
            conv_window = t.cat([inference_state.conv_state, x_now.unsqueeze(-1)], dim=-1)
            new_conv_state = conv_window[:, :, -(self.config.d_conv - 1) :].contiguous()
        else:
            conv_window = x_now.unsqueeze(-1)
            new_conv_state = inference_state.conv_state

        weight = self.conv1d.weight[:, 0, :].to(dtype=x.dtype, device=x.device)
        conv_out = (conv_window * weight[None, :, :]).sum(dim=-1)
        if self.conv1d.bias is not None:
            conv_out = conv_out + self.conv1d.bias.to(dtype=x.dtype, device=x.device)
        x_conv = F.silu(conv_out).unsqueeze(1)
        delta, B, C = self._scan_parameters(x_conv)

        y, ssm_state = selective_scan_recurrent(
            x_conv,
            delta,
            self.A_log,
            B,
            C,
            D=self.D,
            z=z,
            initial_state=inference_state.ssm_state,
            return_last_state=True,
            transition_map=self.transition_map,
        )
        output = self.out_proj(y)
        return output, MambaInferenceState(conv_state=new_conv_state, ssm_state=ssm_state)

class TinyMambaModel(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TinyMambaBlock(config) for _ in range(config.num_layers)])
        self.norm = MambaRMSNorm(config.d_model, eps=config.rms_norm_eps)

    def initial_states(
        self,
        batch: int,
        device: t.device,
        dtype: t.dtype,
    ) -> tuple[MambaInferenceState, ...]:
        return tuple(layer.initial_state(batch, device, dtype) for layer in self.layers)

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        states: tuple[MambaInferenceState, ...] | None = None,
        use_cache: bool = False,
    ) -> tuple[t.Tensor, tuple[MambaInferenceState, ...] | None]:
        hidden_states = self.embed_tokens(input_ids)
        next_states = [] if use_cache else None
        if states is None and input_ids.shape[1] == 1 and use_cache:
            states = self.initial_states(input_ids.shape[0], input_ids.device, hidden_states.dtype)

        for idx, layer in enumerate(self.layers):
            layer_state = None if states is None else states[idx]
            hidden_states, next_state = layer(
                hidden_states,
                inference_state=layer_state,
                use_cache=use_cache,
            )
            if use_cache:
                assert next_states is not None and next_state is not None
                next_states.append(next_state)
        return self.norm(hidden_states), None if next_states is None else tuple(next_states)


class MambaTracker(nn.Module):
    """One Mamba block that names the state after every token: `logits = model(tokens)`, shape (batch, seq, num_states).

    The block's memory is 64 channels x 8 numbers = 512 numbers, flattened into one axis. Each of them has its own
    recurrence, `memory[t] = a[t] * memory[t - 1] + b[t]`, and never meets the others before the memory is read.
    """

    def __init__(self, num_states: int):
        super().__init__()
        config = MambaConfig(vocab_size=2, d_model=32, d_inner=64, d_state=8, d_conv=3, dt_rank=4, num_layers=1, tie_word_embeddings=False)
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def forward(self, tokens: t.Tensor) -> t.Tensor:
        return self.head(self.backbone(tokens)[0])

    def _before_the_scan(self, tokens: t.Tensor) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        block = self.backbone.layers[0]
        x, z = block.in_proj(self.backbone.embed_tokens(tokens)).chunk(2, dim=-1)
        u = F.silu(block._causal_conv(x))
        return u, z, *block._scan_parameters(u)

    @t.no_grad()
    def memory_updates(self, tokens: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        """The multiplier `a` and the added term `b` of all 512 numbers at every token, each (batch, seq, 512)."""
        block = self.backbone.layers[0]
        u, _, delta, B, _ = self._before_the_scan(tokens)
        a, b = discretize_selective_scan(u, delta, block.A_log, B)
        if block.transition_map is not None:
            a = block.transition_map(a)
        return a.flatten(2), b.flatten(2)

    @t.no_grad()
    def logits_from_memory(self, tokens: t.Tensor, memory: t.Tensor) -> t.Tensor:
        """The logits the model gives if its memory after every token is `memory`, shape (batch, seq, 512).

        Everything that doesn't pass through the memory (the current token and the two before it) stays as it is.
        """
        block = self.backbone.layers[0]
        u, z, _, _, C = self._before_the_scan(tokens)
        y = _readout(memory.unflatten(-1, (u.shape[-1], -1)), u, C, block.D, z)
        return self.head(self.backbone.norm(block.out_proj(y)))


def sinusoidal_positions(seq_len: int, d_model: int) -> t.Tensor:
    """The fixed sine and cosine position code of the original Transformer, defined at every position."""
    position = t.arange(seq_len, dtype=t.float32)[:, None]
    frequency = t.exp(-math.log(10000.0) * t.arange(0, d_model, 2, dtype=t.float32) / d_model)
    codes = t.zeros(seq_len, d_model)
    codes[:, 0::2] = t.sin(position * frequency)
    codes[:, 1::2] = t.cos(position * frequency)
    return codes


class TransformerBlock(nn.Module):
    """Pre-norm causal attention and a pre-norm MLP, each with a residual connection."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: t.Tensor) -> t.Tensor:
        q, k, v = (z.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        later = t.ones(x.shape[1], x.shape[1], dtype=t.bool, device=x.device).triu(1)
        mixed = scores.masked_fill(later, -t.inf).softmax(dim=-1) @ v
        x = x + self.proj(mixed.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm2(x))


class TransformerTracker(nn.Module):
    """Two causal attention blocks with sinusoidal positions, about the size of `MambaTracker`."""

    def __init__(self, num_states: int, d_model: int = 24, num_layers: int = 2, num_heads: int = 2):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_states)

    def forward(self, tokens: t.Tensor) -> t.Tensor:
        x = self.embed(tokens) + sinusoidal_positions(tokens.shape[1], self.d_model).to(tokens.device)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
