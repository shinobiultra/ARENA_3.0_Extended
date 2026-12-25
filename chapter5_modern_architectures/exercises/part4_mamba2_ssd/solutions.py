# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

# %%

import copy
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

chapter = "chapter5_modern_architectures"
root_dir = Path(__file__).resolve().parents[3]
exercises_dir = root_dir / chapter / "exercises"
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part4_mamba2_ssd.tests as tests
import part4_mamba2_ssd.utils as utils

if MAIN:
    t.set_num_threads(min(8, t.get_num_threads()))
    _ = t.set_grad_enabled(False)  # nothing is trained in this lesson

# %%

if MAIN:
    reference_model = utils.load_reference_model()
    print(f"{sum(p.numel() for p in reference_model.parameters()) / 1e6:.0f}M parameters, {len(reference_model.backbone.layers)} layers")

# %%

def next_token_log_probs(logits: Tensor, tokens: Tensor) -> Tensor:
    """Log-prob of the token that came next, at every position but the last: [batch, seq - 1]."""
    log_probs = logits[:, :-1].log_softmax(dim=-1)
    return log_probs.gather(-1, tokens[:, 1:, None]).squeeze(-1)


def copy_experiment(
    logits_fn: Callable[[Tensor], Tensor], period: int, n_seqs: int, seed: int
) -> dict[str, dict[str, Tensor]]:
    """Tokens and next-token log-probs for repeated sequences and for the control with a fresh second half."""
    generator = t.Generator().manual_seed(seed)
    first_half = t.randint(100, 50_000, (n_seqs, period), generator=generator)
    new_half = t.randint(100, 50_000, (n_seqs, period), generator=generator)
    results = {}
    for name, second_half in {"repeated": first_half, "fresh": new_half}.items():
        tokens = t.cat([first_half, second_half], dim=1)
        results[name] = {"tokens": tokens, "log_probs": next_token_log_probs(logits_fn(tokens), tokens)}
    return results


if MAIN:
    tests.test_next_token_log_probs(next_token_log_probs)
    tests.test_copy_experiment(copy_experiment)

# %%

if MAIN:
    PERIOD = 40
    reference_logits = lambda tokens: reference_model(tokens).logits
    copying = copy_experiment(reference_logits, PERIOD, n_seqs=1, seed=0)
    utils.plot_copying({name: run["log_probs"][0] for name, run in copying.items()}, PERIOD)

# %%

def poke_layer(model: nn.Module, tokens: Tensor, layer: int, source: int) -> Tensor:
    """Size of the change in one mixer's output, at every position, when its input at `source` is erased: [seq]."""
    mixer = model.backbone.layers[layer].mixer
    outputs = []

    def record(module, args, output):
        outputs.append(output[0].detach().clone())

    def erase(module, args):
        hidden = args[0].clone()
        hidden[:, source] = 0
        return (hidden, *args[1:])

    recorder = mixer.register_forward_hook(record)
    try:
        model(tokens)
        eraser = mixer.register_forward_pre_hook(erase)
        try:
            model(tokens)
        finally:
            eraser.remove()
    finally:
        recorder.remove()

    untouched, poked = outputs
    return (poked - untouched).norm(dim=-1) / untouched.norm(dim=-1).mean()


if MAIN:
    tests.test_poke_layer(poke_layer)

# %%

if MAIN:
    SOURCE = 12
    pokes = {
        layer: {name: poke_layer(reference_model, run["tokens"], layer, SOURCE) for name, run in copying.items()}
        for layer in (4, 9)
    }
    utils.plot_pokes(pokes, SOURCE)
    for layer, curves in pokes.items():
        largest = curves["repeated"][SOURCE + 5 :].argmax().item() + SOURCE + 5
        print(f"layer {layer}: change at position {SOURCE} = {curves['repeated'][SOURCE]:.2f}, "
              f"largest change after position {SOURCE + 4} = {curves['repeated'][largest]:.2f} (at position {largest}); "
              f"same position in the control = {curves['fresh'][largest]:.2f}")

# %%

if MAIN:
    TRY_LAYER, TRY_SOURCE = 10, 25
    utils.plot_pokes({TRY_LAYER: {name: poke_layer(reference_model, run["tokens"], TRY_LAYER, TRY_SOURCE) for name, run in copying.items()}}, TRY_SOURCE)

# %%

def segment_sums(log_decay: Tensor) -> Tensor:
    """Entry [t, s] is the sum of log_decay over steps s+1 to t; -inf above the diagonal. [..., seq] -> [..., seq, seq]."""
    seq = log_decay.shape[-1]
    after_source = t.ones(seq, seq, dtype=t.bool, device=log_decay.device).tril(-1)  # [step, s]: is this step after s?
    steps = log_decay[..., :, None].expand(*log_decay.shape, seq).masked_fill(~after_source, 0.0)
    future = t.ones(seq, seq, dtype=t.bool, device=log_decay.device).triu(1)
    return steps.cumsum(dim=-2).masked_fill(future, -t.inf)


if MAIN:
    tests.test_segment_sums(segment_sums)

# %%

def ssd_matrix(log_decay: Tensor, B: Tensor, C: Tensor) -> Tensor:
    """The matrix of every head: [batch, heads, reading position, written position]."""
    fade = segment_sums(log_decay.transpose(1, 2)).exp()
    match = t.einsum("btn,bsn->bts", C, B)
    return fade * match[:, None]


def ssd_quadratic(X: Tensor, log_decay: Tensor, B: Tensor, C: Tensor) -> Tensor:
    """Apply every head's matrix to that head's values: [batch, seq, heads, head_dim]."""
    return t.einsum("bhts,bshp->bthp", ssd_matrix(log_decay, B, C), X)


if MAIN:
    tests.test_ssd_matrix(ssd_matrix)
    tests.test_ssd_quadratic(ssd_quadratic)

# %%

if MAIN:
    one = t.ones(1, 3, 1)
    print(ssd_matrix(t.tensor([0.9, 0.5, 0.25]).log().reshape(1, 3, 1), one, one)[0, 0])

# %%

def ssd_recurrent(
    X: Tensor, log_decay: Tensor, B: Tensor, C: Tensor, initial_state: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The same operator, one position at a time. Returns the outputs and the final state."""
    batch, seq, heads, head_dim = X.shape
    state = X.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_state is None else initial_state
    outputs = []
    for position in range(seq):
        fade = log_decay[:, position].exp()[..., None, None]
        write = t.einsum("bhp,bn->bhpn", X[:, position], B[:, position])
        state = fade * state + write
        outputs.append(t.einsum("bhpn,bn->bhp", state, C[:, position]))
    return t.stack(outputs, dim=1), state


if MAIN:
    tests.test_ssd_recurrent(ssd_recurrent)

# %%

def ssd_chunked(
    X: Tensor,
    log_decay: Tensor,
    B: Tensor,
    C: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
    cut_chunks: Sequence[int] = (),
) -> tuple[Tensor, Tensor]:
    """The same operator again: a matrix inside each chunk, a recurrence between chunks."""
    batch, seq, heads, head_dim = X.shape
    pad = -seq % chunk_size
    X = F.pad(X, (0, 0, 0, 0, 0, pad)).unflatten(1, (-1, chunk_size))  # [batch, chunk, q, head, p]
    log_decay = F.pad(log_decay, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size)).permute(0, 3, 1, 2)  # [batch, head, chunk, q]
    B = F.pad(B, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size))  # [batch, chunk, q, state]
    C = F.pad(C, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size))

    # Written inside the chunk: a small matrix per chunk
    fade_inside = segment_sums(log_decay).exp()  # [batch, head, chunk, q, k]
    match = t.einsum("bcqn,bckn->bcqk", C, B)
    outputs = t.einsum("bhcqk,bckhp->bcqhp", fade_inside * match[:, None], X)
    # What each chunk adds to the state it hands on: its values, faded to its last position
    writes = t.einsum("bhck,bckhp,bckn->bchpn", fade_inside[..., -1, :], X, B)
    # The fade of the arriving state, from the chunk's start through each position
    fade_arriving = log_decay.cumsum(dim=-1).exp()

    state = X.new_zeros(batch, heads, head_dim, B.shape[-1]) if initial_state is None else initial_state
    carried = []
    for chunk in range(X.shape[1]):
        if chunk in cut_chunks:
            state = t.zeros_like(state)
        carried.append(t.einsum("bqn,bhpn,bhq->bqhp", C[:, chunk], state, fade_arriving[:, :, chunk]))
        state = fade_arriving[:, :, chunk, -1, None, None] * state + writes[:, chunk]
    outputs = outputs + t.stack(carried, dim=1)
    return outputs.flatten(1, 2)[:, :seq], state


if MAIN:
    tests.test_ssd_chunked(ssd_chunked)
    tests.test_cut_chunks(ssd_chunked)

# %%

if MAIN:
    def random_ssd_inputs(seq: int, heads: int = 8, head_dim: int = 32, state: int = 64, seed: int = 0) -> tuple[Tensor, ...]:
        """Random X, log_decay, B and C for one sequence, in float32."""
        generator = t.Generator().manual_seed(seed)
        X = t.randn(1, seq, heads, head_dim, generator=generator)
        log_decay = -0.3 * t.rand(1, seq, heads, generator=generator)
        B, C = t.randn(2, 1, seq, state, generator=generator)
        return X, log_decay, B, C
    
    
    def cpu_ms(function: Callable, *args) -> float:
        """CPU time of the cheapest of five calls, in milliseconds, summed over threads. Unlike wall time, it hardly depends on
        what else the machine is doing."""
        times = []
        for _ in range(5):
            start = time.process_time()
            function(*args)
            times.append(1000 * (time.process_time() - start))
        return min(times)
    
    
    speed_inputs = random_ssd_inputs(2048)
    recurrent_output, _ = ssd_recurrent(*speed_inputs)
    chunk_sizes = [1, 4, 16, 64, 256, 2048]
    chunked_ms = [cpu_ms(ssd_chunked, *speed_inputs, size) for size in chunk_sizes]
    recurrent_ms, matrix_ms = cpu_ms(ssd_recurrent, *speed_inputs), cpu_ms(ssd_quadratic, *speed_inputs)
    utils.plot_chunk_times(chunk_sizes, chunked_ms, recurrent_ms, matrix_ms)
    print("CPU milliseconds: " + ", ".join(f"chunk {size}: {ms:.0f}" for size, ms in zip(chunk_sizes, chunked_ms)) + f"; recurrence: {recurrent_ms:.0f}; matrix: {matrix_ms:.0f}")
    largest_error = max((ssd_chunked(*speed_inputs, size)[0] - recurrent_output).abs().max().item() for size in chunk_sizes)
    print(f"largest difference between any chunk size and the recurrence: {largest_error:.1e} (outputs are of size {recurrent_output.abs().max():.0f})")

# %%

@dataclass(frozen=True)
class Mamba2Config:
    """Sizes of `mamba2-130m`."""

    vocab_size: int = 50288
    d_model: int = 768
    n_layers: int = 24
    d_inner: int = 1536
    n_heads: int = 24
    head_dim: int = 64
    d_state: int = 128
    d_conv: int = 4
    chunk_size: int = 32
    eps: float = 1e-5


@dataclass
class ScanInputs:
    """Everything one layer computes from its input before the scan."""

    gate: Tensor  # [batch, seq, d_inner]
    X: Tensor  # [batch, seq, heads, head_dim], the values after the convolution
    dt: Tensor  # [batch, seq, heads], the step size
    log_decay: Tensor  # [batch, seq, heads], -A * dt
    B: Tensor  # [batch, seq, d_state], the keys
    C: Tensor  # [batch, seq, d_state], the queries

# %%

class Mamba2Mixer(nn.Module):
    """One Mamba-2 layer without its norm and residual connection. Parameter names match the released checkpoint."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        self.xBC_size = config.d_inner + 2 * config.d_state
        self.in_proj = nn.Linear(config.d_model, config.d_inner + self.xBC_size + config.n_heads, bias=False)
        self.conv1d = nn.Conv1d(self.xBC_size, self.xBC_size, config.d_conv, groups=self.xBC_size)
        self.dt_bias = nn.Parameter(t.zeros(config.n_heads))
        self.A_log = nn.Parameter(t.zeros(config.n_heads))
        self.D = nn.Parameter(t.ones(config.n_heads))
        self.norm = nn.RMSNorm(config.d_inner, eps=config.eps)
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=False)

    def scan_inputs(self, hidden: Tensor) -> ScanInputs:
        """From the layer's (normalised) input, [batch, seq, d_model], to everything the scan needs."""
        config = self.config
        gate, xBC, raw_dt = self.in_proj(hidden).split([config.d_inner, self.xBC_size, config.n_heads], dim=-1)
        padded = F.pad(xBC.transpose(1, 2), (config.d_conv - 1, 0))
        xBC = F.silu(self.conv1d(padded)).transpose(1, 2)
        X, B, C = xBC.split([config.d_inner, config.d_state, config.d_state], dim=-1)
        dt = F.softplus(raw_dt + self.dt_bias)
        return ScanInputs(
            gate=gate,
            X=X.unflatten(-1, (config.n_heads, config.head_dim)),
            dt=dt,
            log_decay=-self.A_log.exp() * dt,
            B=B,
            C=C,
        )

    def read_out(self, Y: Tensor, inputs: ScanInputs) -> Tensor:
        """From the scan's output, [batch, seq, heads, head_dim], to the layer's output, [batch, seq, d_model]."""
        Y = (Y + self.D[:, None] * inputs.X).flatten(2)
        return self.out_proj(self.norm(Y * F.silu(inputs.gate)))

    def forward(
        self,
        hidden: Tensor,
        edit_inputs: Callable[[ScanInputs], ScanInputs] | None = None,
        edit_matrix: Callable[[Tensor], Tensor] | None = None,
    ) -> Tensor:
        inputs = self.scan_inputs(hidden)
        if edit_inputs is not None:
            inputs = edit_inputs(inputs)
        written = inputs.X * inputs.dt[..., None]
        if edit_matrix is None:
            Y, _ = ssd_chunked(written, inputs.log_decay, inputs.B, inputs.C, self.config.chunk_size)
        else:
            Y = t.einsum("bhts,bshp->bthp", edit_matrix(ssd_matrix(inputs.log_decay, inputs.B, inputs.C)), written)
        return self.read_out(Y, inputs)


if MAIN:
    tests.test_mixer_by_hand(Mamba2Mixer, Mamba2Config)
    tests.test_mixer_is_causal(Mamba2Mixer, Mamba2Config)

# %%

class Mamba2Block(nn.Module):
    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.norm = nn.RMSNorm(config.d_model, eps=config.eps)
        self.mixer = Mamba2Mixer(config)

    def forward(self, hidden: Tensor, **edits) -> Tensor:
        return hidden + self.mixer(self.norm(hidden), **edits)


class Mamba2Backbone(nn.Module):
    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([Mamba2Block(config) for _ in range(config.n_layers)])
        self.norm_f = nn.RMSNorm(config.d_model, eps=config.eps)


class Mamba2LM(nn.Module):
    """The full language model, with openings to edit any layer's scan inputs or matrices."""

    def __init__(self, config: Mamba2Config):
        super().__init__()
        self.config = config
        self.backbone = Mamba2Backbone(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def run_from(self, hidden: Tensor, first_layer: int, edit_inputs: dict | None = None, edit_matrix: dict | None = None) -> Tensor:
        """Logits, starting from the residual stream just before `first_layer`."""
        for index in range(first_layer, self.config.n_layers):
            hidden = self.backbone.layers[index](
                hidden, edit_inputs=(edit_inputs or {}).get(index), edit_matrix=(edit_matrix or {}).get(index)
            )
        return self.lm_head(self.backbone.norm_f(hidden))

    def forward(self, tokens: Tensor, edit_inputs: dict | None = None, edit_matrix: dict | None = None) -> Tensor:
        return self.run_from(self.backbone.embeddings(tokens), 0, edit_inputs, edit_matrix)

    def residuals(self, tokens: Tensor) -> list[Tensor]:
        """The residual stream just before every layer."""
        hidden = [self.backbone.embeddings(tokens)]
        for block in self.backbone.layers[:-1]:
            hidden.append(block(hidden[-1]))
        return hidden

    def scan_inputs(self, tokens: Tensor, layer: int) -> ScanInputs:
        """What `layer`'s scan sees when the model reads `tokens`."""
        block = self.backbone.layers[layer]
        return block.mixer.scan_inputs(block.norm(self.residuals(tokens)[layer]))

# %%

@dataclass
class MixerCache:
    conv: Tensor  # [batch, d_conv - 1, xBC_size]
    state: Tensor  # [batch, heads, head_dim, d_state]


def empty_cache(mixer: Mamba2Mixer, batch: int) -> MixerCache:
    """The cache before the first token: zeros."""
    config = mixer.config
    return MixerCache(
        conv=t.zeros(batch, config.d_conv - 1, mixer.xBC_size),
        state=t.zeros(batch, config.n_heads, config.head_dim, config.d_state),
    )


def mixer_step(mixer: Mamba2Mixer, hidden: Tensor, cache: MixerCache) -> tuple[Tensor, MixerCache]:
    """One position through one layer, using only the cache for everything that came before."""
    config = mixer.config
    gate, xBC, raw_dt = mixer.in_proj(hidden).split([config.d_inner, mixer.xBC_size, config.n_heads], dim=-1)
    window = t.cat([cache.conv, xBC[:, None]], dim=1)  # [batch, d_conv, xBC_size], oldest first
    xBC = F.silu(t.einsum("bkc,ck->bc", window, mixer.conv1d.weight[:, 0]) + mixer.conv1d.bias)
    X, B, C = xBC.split([config.d_inner, config.d_state, config.d_state], dim=-1)
    X = X.unflatten(-1, (config.n_heads, config.head_dim))
    dt = F.softplus(raw_dt + mixer.dt_bias)
    log_decay = -mixer.A_log.exp() * dt

    state = log_decay.exp()[..., None, None] * cache.state + t.einsum("bhp,bn->bhpn", X * dt[..., None], B)
    Y = t.einsum("bhpn,bn->bhp", state, C)
    inputs = ScanInputs(gate[:, None], X[:, None], dt[:, None], log_decay[:, None], B[:, None], C[:, None])
    return mixer.read_out(Y[:, None], inputs)[:, 0], MixerCache(conv=window[:, 1:], state=state)


if MAIN:
    tests.test_mixer_step(mixer_step, Mamba2Mixer, Mamba2Config, MixerCache)

# %%

if MAIN:
    with t.device("meta"):
        model = Mamba2LM(Mamba2Config())
    model.load_state_dict(utils.load_released_state_dict(), strict=True, assign=True)
    model.requires_grad_(False).eval()
    
    tokens = copying["repeated"]["tokens"]
    logits, reference_result = model(tokens), reference_logits(tokens)
    print(f"largest logit difference to Transformers: {(logits - reference_result).abs().max():.1e} (logits reach {logits.abs().max():.0f})")
    print(f"same top token at {(logits.argmax(-1) == reference_result.argmax(-1)).float().mean():.0%} of positions")
    
    
    def run_one_by_one(model: Mamba2LM, tokens: Tensor) -> tuple[Tensor, list[MixerCache]]:
        """Logits from reading `tokens` one at a time, and the caches after the last one."""
        caches = [empty_cache(block.mixer, len(tokens)) for block in model.backbone.layers]
        logits = []
        for token in tokens.T:
            hidden = model.backbone.embeddings(token)
            for index, block in enumerate(model.backbone.layers):
                output, caches[index] = mixer_step(block.mixer, block.norm(hidden), caches[index])
                hidden = hidden + output
            logits.append(model.lm_head(model.backbone.norm_f(hidden)))
        return t.stack(logits, dim=1), caches
    
    
    step_logits, caches = run_one_by_one(model, tokens)
    size = sum(cache.conv.numel() + cache.state.numel() for cache in caches)
    print(f"largest logit difference, one token at a time: {(step_logits - logits).abs().max():.1e}")
    print(f"everything the model remembers after {tokens.shape[1]} tokens: {size / 1e6:.1f}M numbers, and the same after a million tokens")

# %%

def layer_matrices(inputs: ScanInputs) -> Tensor:
    """The matrix from a layer's values X (not dt * X) to its scan output, for every head: [batch, heads, seq, seq]."""
    return ssd_matrix(inputs.log_decay, inputs.B, inputs.C) * inputs.dt.transpose(1, 2)[:, :, None, :]


if MAIN:
    tests.test_layer_matrices(layer_matrices, ScanInputs)

# %%

if MAIN:
    SHOWN = [(4, 19), (4, 0), (4, 8), (9, 0)]
    layer_inputs = {layer: model.scan_inputs(tokens, layer) for layer in (4, 9)}
    utils.plot_matrices({f"layer {layer}, head {head}": layer_matrices(layer_inputs[layer])[0, head] for layer, head in SHOWN})

# %%

def offset_scores(match: Tensor, period: int, offsets: Sequence[int]) -> Tensor:
    """How far the mean match at each offset stands out from the first copy's background, in standard deviations."""
    readers = t.arange(period + 5, 2 * period)
    background = match[:, readers, :period]
    on_offset = t.stack([match[:, readers, readers - offset].mean() for offset in offsets])
    return (on_offset - background.mean()) / background.std()


if MAIN:
    tests.test_offset_scores(offset_scores)

# %%

if MAIN:
    def all_offset_scores(run: dict[str, Tensor], period: int, offsets: Sequence[int]) -> Tensor:
        """`offset_scores` for every layer: [layers, offsets]."""
        rows = []
        for block, hidden in zip(model.backbone.layers, model.residuals(run["tokens"])):
            inputs = block.mixer.scan_inputs(block.norm(hidden))
            rows.append(offset_scores(t.einsum("btn,bsn->bts", inputs.C, inputs.B), period, offsets))
        return t.stack(rows)
    
    
    my_logits = lambda batch: model(batch)
    search_40, search_25 = (copy_experiment(my_logits, period, n_seqs=4, seed=1) for period in (40, 25))
    offsets_40, offsets_25 = range(36, 43), range(21, 28)
    panels = {
        "period 40": all_offset_scores(search_40["repeated"], 40, offsets_40),
        "period 25": all_offset_scores(search_25["repeated"], 25, offsets_25),
        "control: fresh second half": all_offset_scores(search_40["fresh"], 40, offsets_40),
    }
    utils.plot_offset_scores(panels, dict(zip(panels, (offsets_40, offsets_25, offsets_40))))
    print("layer:       " + "".join(f"{layer:>5d}" for layer in range(24)))
    print("39 of 40:    " + "".join(f"{score:5.1f}" for score in panels["period 40"][:, 3]))
    print("24 of 25:    " + "".join(f"{score:5.1f}" for score in panels["period 25"][:, 3]))

# %%

if MAIN:
    MATCHING = [layer for layer in range(24) if min(panels["period 40"][layer, 3], panels["period 25"][layer, 3]) > 2.5]
    OTHERS = [layer for layer in range(24) if layer not in MATCHING]
    print("layers above 2.5 at both periods:", MATCHING)

# %%

def impulse_response(inputs: ScanInputs, head: int, source: int, chunk_size: int) -> dict[str, Tensor]:
    """One head's response at every position to a nudge of its value at `source`: predicted, measured, and with the state cut."""
    nudge = inputs.X[0, source, head]
    nudged = inputs.X.clone()
    nudged[0, source, head] += nudge

    def response(cut_chunks: Sequence[int]) -> Tensor:
        plain, moved = (
            ssd_chunked(X * inputs.dt[..., None], inputs.log_decay, inputs.B, inputs.C, chunk_size, cut_chunks=cut_chunks)[0]
            for X in (inputs.X, nudged)
        )
        return (moved - plain)[0, :, head] @ nudge / nudge.square().sum()

    return {
        "predicted": layer_matrices(inputs)[0, head, :, source],
        "measured": response(()),
        "cut": response((1,)),
    }


if MAIN:
    tests.test_impulse_response(impulse_response, ScanInputs)

# %%

if MAIN:
    ECHO_LAYER, ECHO_HEAD = 4, 19
    evaluation = copy_experiment(my_logits, PERIOD, n_seqs=8, seed=2)["repeated"]
    echo_inputs = model.scan_inputs(evaluation["tokens"][:1], ECHO_LAYER)
    echo = impulse_response(echo_inputs, ECHO_HEAD, SOURCE, chunk_size=PERIOD)
    utils.plot_impulse(echo, SOURCE, f"layer {ECHO_LAYER}, head {ECHO_HEAD}: response to one value written at position {SOURCE}")
    biggest = echo["measured"][SOURCE + 1 :].abs().argmax().item() + SOURCE + 1
    print(f"largest |predicted - measured|: {(echo['predicted'] - echo['measured']).abs().max():.1e}")
    print(f"response at position {SOURCE}: {echo['measured'][SOURCE]:+.4f}; largest later response: {echo['measured'][biggest]:+.4f} at position {biggest}")
    print(f"largest response after position {PERIOD - 1} with the state erased: {echo['cut'][PERIOD:].abs().max():.1e}")

# %%

def remove_diagonal(matrix: Tensor, offset: int, first_reader: int) -> Tensor:
    """Zero the entries `offset` positions back from every reader from `first_reader` on."""
    edited = matrix.clone()
    readers = t.arange(first_reader, matrix.shape[-1])
    edited[..., readers, readers - offset] = 0
    return edited


if MAIN:
    tests.test_remove_diagonal(remove_diagonal)

# %%

if MAIN:
    one_sequence = evaluation["tokens"][:1]
    without_layer_4 = model(one_sequence, edit_matrix={4: lambda matrix: remove_diagonal(matrix, PERIOD - 1, PERIOD)})
    raw_curves = {
        "untouched": evaluation["log_probs"][0, -PERIOD:],
        "layer 4 without its second diagonal": next_token_log_probs(without_layer_4, one_sequence)[0, -PERIOD:],
    }
    utils.plot_second_copy(raw_curves, "one sequence")

# %%

def copy_score(logits: Tensor, tokens: Tensor, start: int) -> Tensor:
    """Mean log-prob of the second copy, per sequence. `start` is its first position; we skip the first few tokens, where
    the model can't know yet that a repeat has begun."""
    return next_token_log_probs(logits, tokens)[:, start + 4 :].mean(dim=1)


def knockout_study(model: Mamba2LM, tokens: Tensor, period: int, layers: Sequence[int]) -> dict[str, Tensor]:
    """Change of the copy score when one diagonal is removed from one layer: {"diagonal", "control"} -> [layers, seqs]."""
    hidden = model.residuals(tokens)
    untouched = copy_score(model(tokens), tokens, period)
    changes = {}
    for name, offset in {"diagonal": period - 1, "control": period - 4}.items():
        rows = []
        for layer in layers:
            edit = {layer: lambda matrix, offset=offset: remove_diagonal(matrix, offset, period)}
            logits = model.run_from(hidden[layer], layer, edit_matrix=edit)
            rows.append(copy_score(logits, tokens, period) - untouched)
        changes[name] = t.stack(rows)
    return changes


if MAIN:
    tests.test_knockout_study(knockout_study, Mamba2LM, Mamba2Config)

# %%

if MAIN:
    eval_tokens = evaluation["tokens"]
    knockouts = knockout_study(model, eval_tokens, PERIOD, range(24))
    labels = {"diagonal": "the diagonal removed", "control": "a diagonal three steps to the side removed (control)"}
    damage = {labels[name]: [utils.bootstrap_interval(row) for row in rows] for name, rows in knockouts.items()}
    utils.plot_knockouts(damage, panels["period 40"][:, 3])
    print(f"untouched copy score: {copy_score(model(eval_tokens), eval_tokens, PERIOD).mean():.2f}")
    for layer in MATCHING:
        (mean, low, high), (control, *_) = damage[labels["diagonal"]][layer], damage[labels["control"]][layer]
        print(f"layer {layer:2d}: diagonal removed {mean:+.2f} (95% interval {low:+.2f} to {high:+.2f}); control {control:+.2f}")

# %%

def shift_keys(inputs: ScanInputs, by: int) -> ScanInputs:
    """File the value of position s under the key of position s - by."""
    keys = t.zeros_like(inputs.B)
    keys[:, by:] = inputs.B[:, : inputs.B.shape[1] - by]
    return replace(inputs, B=keys)


def candidate_log_probs(logits: Tensor, tokens: Tensor, period: int, steps: Sequence[int]) -> Tensor:
    """Mean log-prob, over readers in the second copy, of the token k positions after the reader: [n_seqs, len(steps)]."""
    readers = t.arange(period + 4, 2 * period - max(steps))
    log_probs = logits[:, readers].log_softmax(dim=-1)
    columns = [log_probs.gather(-1, tokens[:, readers + step, None]).squeeze(-1).mean(dim=1) for step in steps]
    return t.stack(columns, dim=1)


if MAIN:
    tests.test_shift_keys(shift_keys, ScanInputs)
    tests.test_candidate_log_probs(candidate_log_probs)

# %%

if MAIN:
    STEPS = (0, 1, 2, 3)
    
    
    def edited_candidates(layers: Sequence[int], edit_inputs=None, edit_matrix=None) -> Tensor:
        """Candidate log-probs on the evaluation sequences with the same edit in every layer of `layers`: [n_seqs, steps]."""
        edits = {"edit_inputs": edit_inputs, "edit_matrix": edit_matrix}
        logits = model(eval_tokens, **{name: dict.fromkeys(layers, edit) for name, edit in edits.items() if edit is not None})
        return candidate_log_probs(logits, eval_tokens, PERIOD, STEPS)
    
    
    candidates = {
        "intact": edited_candidates([]),
        "control\ndiagonal\nremoved": edited_candidates(MATCHING, edit_matrix=lambda m: remove_diagonal(m, PERIOD - 4, PERIOD)),
        "diagonal\nremoved": edited_candidates(MATCHING, edit_matrix=lambda m: remove_diagonal(m, PERIOD - 1, PERIOD)),
        "keys shifted,\nother layers": edited_candidates(OTHERS, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
        "keys\nshifted": edited_candidates(MATCHING, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
    }
    print("mean log-prob of the token k positions after the one just read")
    print(f"{'':>26s}" + "".join(f"  k = {step}  " for step in STEPS))
    for name, values in candidates.items():
        print(f"{name.replace(chr(10), ' '):>26s}" + "".join(f"{value:8.2f} " for value in values.mean(0)))
    shifted = candidates["keys\nshifted"]
    print("keys shifted, k = 2 minus k = 1: {:+.2f} (95% interval {:+.2f} to {:+.2f})".format(*utils.bootstrap_interval(shifted[:, 2] - shifted[:, 1])))

# %%

def plot_evidence(matrix: Tensor, echo: dict[str, Tensor], source: int, candidates: dict[str, Tensor]) -> plt.Figure:
    """The pattern, one write followed through it, and the model's expectations after each edit."""
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(18, 5), width_ratios=(1, 1.3, 1.5))
    size = matrix.abs()
    left.imshow(size, cmap="magma", vmin=0, vmax=float(size.quantile(0.995)))
    left.set(title="Where the head looks: |M|", xlabel="written position s", ylabel="reading position t")

    for (name, curve), style in zip(echo.items(), ("-", "o", "x")):
        middle.plot(curve, style, ms=4, label="state erased at the join" if name == "cut" else name)
    middle.axvline(source, color="black", ls=":", lw=1)
    middle.set(title=f"One value, written at position {source}", xlabel="reading position t", ylabel="response per unit written")
    middle.legend(frameon=False)

    for step, color, shift in ((1, "#2a6f97", -0.19), (2, "#e08e2b", 0.19)):
        stats = t.tensor([utils.bootstrap_interval(values[:, step]) for values in candidates.values()])
        places = [index + shift for index in range(len(candidates))]
        label = {1: "the next token", 2: "the one after it"}[step]
        right.bar(places, stats[:, 0], width=0.36, color=color, label=f"{label} (k = {step})")
        right.vlines(places, stats[:, 1], stats[:, 2], color="black", lw=1)
    right.set_xticks(range(len(candidates)), list(candidates))
    right.set(title="What the model expects in the second copy", ylabel="mean log-prob (0 = certain)")
    right.set_ylim(top=0, bottom=1.3 * right.get_ylim()[0])
    right.legend(frameon=False, loc="lower center", ncols=2)
    figure.tight_layout()
    return figure


if MAIN:
    tests.test_plot_evidence(plot_evidence)

# %%

if MAIN:
    figure = plot_evidence(layer_matrices(echo_inputs)[0, ECHO_HEAD], echo, SOURCE, candidates)
    plt.show()

# %%

if MAIN:
    TRY_BY, TRY_LAYERS = 2, MATCHING
    tried = edited_candidates(TRY_LAYERS, edit_inputs=lambda inputs: shift_keys(inputs, TRY_BY)).mean(0)
    print(f"keys shifted by {TRY_BY} in layers {TRY_LAYERS}")
    print("   ".join(f"k = {step}: {value:.2f}" for step, value in zip(STEPS, tried)))

# %%

if MAIN:
    gap_generator = t.Generator().manual_seed(3)
    first_copy = t.randint(100, 50_000, (4, PERIOD), generator=gap_generator)
    random_filler = t.randint(100, 50_000, (4, 320), generator=gap_generator)
    fillers = {"random tokens": random_filler, "one token, repeated": t.full_like(random_filler, 253)}
    
    
    def second_copy_log_probs(filler: Tensor) -> Tensor:
        """Per-token log-probs of the second copy, after `filler`: [n_seqs, period]."""
        gap_tokens = t.cat([first_copy, filler, first_copy], dim=1)
        return next_token_log_probs(model(gap_tokens), gap_tokens)[:, -PERIOD:]
    
    
    at_320 = {name: second_copy_log_probs(filler) for name, filler in fillers.items()}
    utils.plot_second_copy({name: curves[0] for name, curves in at_320.items()}, "one sequence, 320 tokens of filler between the copies")

# %%

if MAIN:
    GAPS = [0, 80, 160, 320]
    by_filler = {
        name: [(at_320[name] if gap == 320 else second_copy_log_probs(filler[:, :gap]))[:, 5:].mean(dim=1) for gap in GAPS]
        for name, filler in fillers.items()
    }
    print(f"{'gap':>22s}" + "".join(f"{gap:>8d}" for gap in GAPS))
    for name, rows in by_filler.items():
        print(f"{name:>22s}" + "".join(f"{row.mean():8.2f}" for row in rows))

# %%

if MAIN:
    def step_sizes_and_survival(filler: Tensor) -> tuple[list[float], float]:
        """In the matching layers: the mean step size in the first copy, filler and second copy (without the first five tokens of
        each), and how much of the first copy the filler's fades leave, in the 12 slowest-fading heads of each layer."""
        gap_tokens = t.cat([first_copy, filler, first_copy], dim=1)
        steps, survival = [], []
        for layer, hidden in enumerate(model.residuals(gap_tokens)):
            if layer in MATCHING:
                block = model.backbone.layers[layer]
                inputs = block.mixer.scan_inputs(block.norm(hidden))
                steps.append(t.stack([part[:, 5:].mean() for part in inputs.dt.split([PERIOD, filler.shape[1], PERIOD], dim=1)]))
                left = inputs.log_decay[:, PERIOD:-PERIOD].sum(dim=1).exp().mean(dim=0)
                survival.append(left.topk(12).values.mean())
        return t.stack(steps).mean(dim=0).tolist(), float(t.stack(survival).mean())
    
    
    print(f"{'320 tokens of':>22s}   step size: first copy   filler   second copy   | left of the first copy")
    for name, filler in fillers.items():
        (first, middle, second), left = step_sizes_and_survival(filler)
        print(f"{name:>22s}   {first:21.2f}   {middle:6.2f}   {second:11.2f}   | {left:.0%}")

# %%

def edit_gap(inputs: ScanInputs, gap: slice, fade: bool, write: bool) -> ScanInputs:
    """Switch off fading, writing or both at the positions in `gap`."""
    log_decay, keys = inputs.log_decay.clone(), inputs.B.clone()
    if not fade:
        log_decay[:, gap] = 0
    if not write:
        keys[:, gap] = 0
    return replace(inputs, log_decay=log_decay, B=keys)


def gap_study(
    model: Mamba2LM, first_copy: Tensor, filler: Tensor, layers: Sequence[int]
) -> dict[tuple[bool, bool], Tensor]:
    """Copy scores for the four combinations of (fade, write) during the filler: [n_seqs] each."""
    tokens = t.cat([first_copy, filler, first_copy], dim=1)
    second_start = first_copy.shape[1] + filler.shape[1]
    gap = slice(first_copy.shape[1], second_start)
    scores = {}
    for fade in (True, False):
        for write in (True, False):
            edit = lambda inputs, fade=fade, write=write: edit_gap(inputs, gap, fade, write)
            logits = model(tokens, edit_inputs=dict.fromkeys(layers, edit))
            scores[fade, write] = copy_score(logits, tokens, second_start)
    return scores


if MAIN:
    tests.test_edit_gap(edit_gap, ScanInputs)
    tests.test_gap_study(gap_study, Mamba2LM, Mamba2Config)

# %%

if MAIN:
    study = gap_study(model, first_copy, random_filler, MATCHING)
    CELL_NAMES = {(True, True): "fades, writes\n(untouched)", (False, True): "writes,\ndoesn't fade", (True, False): "fades,\ndoesn't write", (False, False): "neither"}
    cells = {CELL_NAMES[key]: utils.bootstrap_interval(study[key]) for key in CELL_NAMES}
    utils.plot_gaps(GAPS, {name: [utils.bootstrap_interval(row) for row in rows] for name, rows in by_filler.items()}, cells, max(GAPS))
    for name, (mean, low, high) in cells.items():
        print(f"{name.replace(chr(10), ' '):>28s}: {mean:6.2f}  (95% interval {low:.2f} to {high:.2f})")

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",  # a ranking, worst first, such as "RANDOM160 < RANDOM320 = SHUFFLED160 < SHUFFLED320"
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
        "Q1": Interval("d", points=2),
        "Q2": Interval("a", points=2),
        "Q3": Ranking("SHUFFLED320 < SHUFFLED160 < RANDOM320 < RANDOM160"),
        "Q4": Interval("b", points=4),
        "Q5": Interval("e", points=4),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    quiz_generator = t.Generator().manual_seed(4)
    quiz_copy = t.randint(100, 50_000, (8, PERIOD), generator=quiz_generator)
    two_copies, three_copies = quiz_copy.repeat(1, 2), quiz_copy.repeat(1, 3)

    def quiz_score(tokens: Tensor, start: int, layers: Sequence[int] = (), edit_inputs=None, edit_matrix=None) -> Tensor:
        """Copy score per sequence, with the same edit in every layer of `layers`."""
        edits = {"edit_inputs": edit_inputs, "edit_matrix": edit_matrix}
        logits = model(tokens, **{name: dict.fromkeys(layers, edit) for name, edit in edits.items() if edit is not None})
        return copy_score(logits, tokens, start)

    # Q1: count the entries that the cut removes
    positions = t.arange(64)
    before = positions[:, None] >= positions
    removed = before & (positions[:, None] >= 32) & (positions < 32)
    q1 = float(removed.sum() / before.sum())
    print(f"Q1: {int(removed.sum())} of {int(before.sum())} entries = {q1:.3f}")

    # Q2: the diagonal removed from half of each layer's heads
    half_edits = {"fastest": {}, "slowest": {}}
    for layer in MATCHING:
        order = model.scan_inputs(two_copies, layer).log_decay.mean(dim=(0, 1)).argsort()
        for name, heads in (("fastest", order[:12]), ("slowest", order[12:])):
            keep = t.ones(24, dtype=t.bool)
            keep[heads] = False
            half_edits[name][layer] = lambda matrix, keep=keep: t.where(
                keep[:, None, None], matrix, remove_diagonal(matrix, PERIOD - 1, PERIOD)
            )
    untouched = quiz_score(two_copies, PERIOD)
    collapsed = quiz_score(two_copies, PERIOD, MATCHING, edit_matrix=lambda matrix: remove_diagonal(matrix, PERIOD - 1, PERIOD))
    half = {name: copy_score(model(two_copies, edit_matrix=edit), two_copies, PERIOD) for name, edit in half_edits.items()}
    shares = {name: float((score - untouched).mean() / (collapsed - untouched).mean()) for name, score in half.items()}
    q2 = shares["fastest"]
    print(f"Q2: copy score untouched {untouched.mean():.2f}, all 24 heads {collapsed.mean():.2f}, "
          f"12 fastest {half['fastest'].mean():.2f} (share {q2:.2f}), 12 slowest {half['slowest'].mean():.2f} (share {shares['slowest']:.2f})")

    # Q3: random and shuffled fillers
    random_tokens = t.randint(100, 50_000, (8, 320), generator=quiz_generator)
    shuffled_tokens = t.cat(
        [t.stack([row[t.randperm(PERIOD, generator=quiz_generator)] for row in quiz_copy]) for _ in range(8)], dim=1
    )
    q3 = {}
    for name, filler in {"RANDOM": random_tokens, "SHUFFLED": shuffled_tokens}.items():
        for length in (160, 320):
            sequence = t.cat([quiz_copy, filler[:, :length], quiz_copy], dim=1)
            mean, low, high = utils.bootstrap_interval(quiz_score(sequence, PERIOD + length))
            q3[f"{name}{length}"] = mean
            print(f"Q3: {name}{length} {mean:.2f} (95% interval {low:.2f} to {high:.2f})")

    # Q4: three copies, with the diagonal to the first or to the second copy removed
    q4_runs = {"untouched": quiz_score(three_copies, 2 * PERIOD)}
    for name, offset in {"first copy cut off": 2 * PERIOD - 1, "second copy cut off": PERIOD - 1}.items():
        q4_runs[name] = quiz_score(
            three_copies, 2 * PERIOD, MATCHING, edit_matrix=lambda matrix, offset=offset: remove_diagonal(matrix, offset, 2 * PERIOD)
        )
    q4 = float(q4_runs["first copy cut off"].mean())
    print("Q4: third copy " + ", ".join("{} {:.2f} ({:.2f} to {:.2f})".format(name, *utils.bootstrap_interval(v)) for name, v in q4_runs.items()))
    steps = [part[:, 5:].mean() for layer in MATCHING for part in model.scan_inputs(three_copies, layer).dt.split(PERIOD, dim=1)]
    print("    mean step size in copies 1, 2 and 3: " + ", ".join(f"{t.stack(steps[copy_index::3]).mean():.2f}" for copy_index in range(3)))

    # Q5: keys and queries shifted together
    def shift_both(inputs: ScanInputs) -> ScanInputs:
        queries = shift_keys(replace(inputs, B=inputs.C), 1).B
        return replace(shift_keys(inputs, 1), C=queries)

    q5_runs = {
        "untouched": untouched,
        "keys": quiz_score(two_copies, PERIOD, MATCHING, edit_inputs=lambda inputs: shift_keys(inputs, 1)),
        "both": quiz_score(two_copies, PERIOD, MATCHING, edit_inputs=shift_both),
    }
    q5 = float(q5_runs["both"].mean())
    print("Q5: copy score " + ", ".join("{} {:.2f} ({:.2f} to {:.2f})".format(name, *utils.bootstrap_interval(v)) for name, v in q5_runs.items()))

    utils.plot_quiz_runs({
        "Q1: fraction of entries cut": {"cut": q1, "left": 1 - q1},
        "Q2: diagonal removed from": {"no head": float(untouched.mean()), "12 fastest": float(half["fastest"].mean()),
                                      "12 slowest": float(half["slowest"].mean()), "all 24": float(collapsed.mean())},
        "Q3: filler": {name[:-3] + "\n" + name[-3:]: value for name, value in q3.items()},
        "Q4: third copy": {name.replace(" ", "\n", 1): float(value.mean()) for name, value in q4_runs.items()},
        "Q5: shifted": {name: float(value.mean()) for name, value in q5_runs.items()},
    })

    # The written key must match what these runs produced.
    LOG_PROB_EDGES = (-12, -8, -4, -1)
    edges = {"Q1": (0.15, 0.3, 0.45, 0.6), "Q2": (0.15, 0.35, 0.6, 0.85), "Q4": LOG_PROB_EDGES, "Q5": LOG_PROB_EDGES}
    for question, value in {"Q1": q1, "Q2": q2, "Q4": q4, "Q5": q5}.items():
        letter = "abcde"[sum(value >= edge for edge in edges[question])]
        assert quiz.questions[question].key == letter, f"{question}: the key says {quiz.questions[question].key}, the runs say {letter}"
    q3_key = Ranking.from_values(q3, eps=0.3).key_text
    assert quiz.questions["Q3"].key_text == q3_key, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The written key matches the key runs.")

# %%

if MAIN:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

    X_gpu, log_decay_gpu, B_gpu, C_gpu = (value.cuda() for value in random_ssd_inputs(256))
    ours, _ = ssd_chunked(X_gpu, log_decay_gpu, B_gpu, C_gpu, 64)
    # The kernel multiplies x and A by dt itself, so we pass A = -1, dt = -log_decay and x / dt.
    dt_gpu = -log_decay_gpu
    fused = mamba_chunk_scan_combined(
        X_gpu / dt_gpu[..., None], dt_gpu, -t.ones(X_gpu.shape[2], device="cuda"), B_gpu[:, :, None], C_gpu[:, :, None], chunk_size=64
    )
    print(f"largest difference between your function and the fused kernel: {(ours - fused).abs().max():.1e}")

# %%
