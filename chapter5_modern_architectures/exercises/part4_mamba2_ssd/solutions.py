# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

# %%

import copy
import sys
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
    embedding, unembedding = reference_model.backbone.embeddings.weight, reference_model.lm_head.weight
    total = sum(p.numel() for p in reference_model.parameters())
    print(f"{len(reference_model.backbone.layers)} layers, {(total - unembedding.numel()) / 1e6:.0f}M parameters "
          f"({total / 1e6:.0f}M if you count the embedding twice; the unembedding is the same matrix: {t.equal(embedding, unembedding)})")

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
    speed_inputs = utils.random_ssd_inputs(2048)
    recurrent_output, _ = ssd_recurrent(*speed_inputs)
    chunk_sizes = [1, 4, 16, 64, 256, 2048]
    chunked_ms = [utils.cpu_ms(ssd_chunked, *speed_inputs, size) for size in chunk_sizes]
    recurrent_ms, matrix_ms = utils.cpu_ms(ssd_recurrent, *speed_inputs), utils.cpu_ms(ssd_quadratic, *speed_inputs)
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
        if edit_matrix is None:
            written = inputs.X * inputs.dt[..., None]
            Y, _ = ssd_chunked(written, inputs.log_decay, inputs.B, inputs.C, self.config.chunk_size)
        else:  # the same operator as one matrix per head; you'll write `layer_matrices` in Exercise 10
            Y = t.einsum("bhts,bshp->bthp", edit_matrix(layer_matrices(inputs)), inputs.X)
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
    
    
    config = model.config
    size = config.n_layers * ((config.d_conv - 1) * (config.d_inner + 2 * config.d_state) + config.n_heads * config.head_dim * config.d_state)
    print(f"everything the model remembers between two tokens: {size / 1e6:.1f}M numbers, however long the text")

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


def remove_same_weight(matrix: Tensor, edited: Tensor) -> Tensor:
    """The control for an edit that set some entries of `matrix` to zero. Those entries stay. For every head and reader, other
    entries are set to zero instead, largest first, until at least as much weight |M| is gone (or nothing else is left)."""
    budget = (matrix - edited).abs().sum(dim=-1, keepdim=True)
    others, order = edited.abs().sort(dim=-1, descending=True)
    chosen = (others.cumsum(dim=-1) - others < budget) & (others > 0)
    return matrix.masked_fill(t.zeros_like(chosen).scatter(-1, order, chosen), 0)


def knockout_study(model: Mamba2LM, tokens: Tensor, period: int, layers: Sequence[int]) -> dict[str, Tensor]:
    """Change of the copy score when one layer loses its diagonal, or the same weight elsewhere: {"diagonal", "control"} -> [layers, seqs]."""
    hidden = model.residuals(tokens)
    untouched = copy_score(model(tokens), tokens, period)
    without_diagonal = lambda matrix: remove_diagonal(matrix, period - 1, period)
    edits = {
        "diagonal": without_diagonal,
        "control": lambda matrix: remove_same_weight(matrix, without_diagonal(matrix)),
    }
    changes = {}
    for name, edit in edits.items():
        rows = []
        for layer in layers:
            logits = model.run_from(hidden[layer], layer, edit_matrix={layer: edit})
            rows.append(copy_score(logits, tokens, period) - untouched)
        changes[name] = t.stack(rows)
    return changes


if MAIN:
    tests.test_knockout_study(knockout_study, Mamba2LM, Mamba2Config)

# %%

if MAIN:
    eval_tokens = evaluation["tokens"]
    knockouts = knockout_study(model, eval_tokens, PERIOD, range(24))
    labels = {"diagonal": "the diagonal removed", "control": "at least the same weight removed elsewhere (control)"}
    damage = {labels[name]: [utils.bootstrap_interval(row) for row in rows] for name, rows in knockouts.items()}
    utils.plot_knockouts(damage, panels["period 40"][:, 3])
    without_diagonal = dict.fromkeys(MATCHING, lambda matrix: remove_diagonal(matrix, PERIOD - 1, PERIOD))
    for name, edit in {"untouched": None, "diagonal removed from all seven at once": without_diagonal}.items():
        print(f"copy score, {name}: {copy_score(model(eval_tokens, edit_matrix=edit), eval_tokens, PERIOD).mean():.2f}")
    for layer in MATCHING:
        (mean, low, high), (control, *_) = damage[labels["diagonal"]][layer], damage[labels["control"]][layer]
        print(f"layer {layer:2d}: diagonal removed {mean:+.2f} (95% interval {low:+.2f} to {high:+.2f}); control {control:+.2f}")

# %%

def successor_mask(tokens: Tensor) -> Tensor:
    """True at [b, t, s] if s <= t and the token just before s equals the token at t: [batch, seq, seq]."""
    batch, seq = tokens.shape
    mask = t.zeros(batch, seq, seq, dtype=t.bool)
    mask[:, :, 1:] = tokens[:, :, None] == tokens[:, None, :-1]
    return mask.tril()


def plot_lookup(axis: plt.Axes, matrix: Tensor, targets: Tensor, title: str) -> None:
    """One head's |M| as a heatmap, with a circle around every entry where `targets` is true."""
    utils.show_matrix(axis, matrix, title)
    readers, written = targets.nonzero(as_tuple=True)
    axis.scatter(written, readers, s=60, facecolors="none", edgecolors="#4cc9f0", linewidths=1, label="after my earlier copy")


if MAIN:
    tests.test_successor_mask(successor_mask)
    tests.test_plot_lookup(plot_lookup)

# %%

if MAIN:
    def shuffle_second_half(first_copy: Tensor, seed: int) -> Tensor:
        """`first_copy`, followed by the same tokens in a random order."""
        return t.cat([first_copy, first_copy[:, t.randperm(PERIOD, generator=t.Generator().manual_seed(seed))]], dim=1)
    
    
    def share_on_target(tokens: Tensor) -> Tensor:
        """How often the largest entry of a second-half reader is one of the mask's: [matching layers, heads]."""
        targets, shares = successor_mask(tokens)[:, None, PERIOD:].expand(-1, 24, -1, -1), []
        for layer in MATCHING:
            largest = layer_matrices(model.scan_inputs(tokens, layer))[:, :, PERIOD:].abs().argmax(dim=-1, keepdim=True)
            shares.append(targets.gather(-1, largest).float().mean(dim=(0, 2, 3)))
        return t.stack(shares)
    
    
    search_tokens = t.randint(100, 50_000, (8, PERIOD), generator=t.Generator().manual_seed(5))
    best = int(share_on_target(shuffle_second_half(search_tokens, seed=5)).argmax())
    LOOK_LAYER, LOOK_HEAD = MATCHING[best // 24], best % 24
    mixed_tokens = shuffle_second_half(eval_tokens[:, :PERIOD], seed=6)
    
    
    def draw_both_orders(left: plt.Axes, right: plt.Axes) -> None:
        """The chosen head on one new sequence: the same order twice, and with the second half shuffled."""
        same, mixed = (layer_matrices(model.scan_inputs(sequence[:1], LOOK_LAYER))[0, LOOK_HEAD] for sequence in (eval_tokens, mixed_tokens))
        utils.show_matrix(left, same, f"Forty tokens, twice (layer {LOOK_LAYER}, head {LOOK_HEAD})")
        plot_lookup(right, mixed, successor_mask(mixed_tokens[:1])[0], "Second half shuffled")
        right.plot(range(1, PERIOD + 1), range(PERIOD, 2 * PERIOD), ":", color="white", lw=1, label="39 back")
        right.legend(loc="upper right", fontsize=8, labelcolor="white", facecolor="black")
    
    
    draw_both_orders(*plt.subplots(1, 2, figsize=(12, 5.6))[1])
    plt.show()
    shares = share_on_target(mixed_tokens)
    print(f"largest entry on a circle, on eight new sequences: {shares.flatten()[best]:.0%} of readers in this head, "
          f"{shares.median():.0%} in the median head, {shares[MATCHING.index(ECHO_LAYER), ECHO_HEAD]:.0%} in layer {ECHO_LAYER}, head {ECHO_HEAD}")

# %%

def shuffle_blocks(first_copy: Tensor, order: Sequence[int]) -> Tensor:
    """The first copy, followed by its equally long blocks in a new order."""
    blocks = first_copy.unflatten(1, (len(order), -1))
    return t.cat([first_copy, blocks[:, list(order)].flatten(1)], dim=1)


def score_successors(logits: Tensor, tokens: Tensor, readers: Tensor, step: int = 1) -> tuple[Tensor, Tensor]:
    """For every reader, the log-prob of the token `step` positions on, and whether it is the model's top guess: [n_seqs, readers] each."""
    log_probs = logits[:, readers].log_softmax(dim=-1)
    targets = tokens[:, readers + step]
    return log_probs.gather(-1, targets[..., None]).squeeze(-1), log_probs.argmax(dim=-1) == targets


def shuffle_study(
    model: Mamba2LM, tokens: Tensor, period: int, readers: Tensor, layers: Sequence[int]
) -> dict[str, tuple[Tensor, Tensor]]:
    """Scores at `readers` when entries at the old distance, with the same weight, or with the same content are removed."""
    mask = successor_mask(tokens)[:, None]  # the same for every head
    without_content = lambda matrix: matrix.masked_fill(mask, 0)
    edits = {
        "untouched": None,
        "old distance": lambda matrix: remove_diagonal(matrix, period - 1, period),
        "same weight": lambda matrix: remove_same_weight(matrix, without_content(matrix)),
        "content": without_content,
    }
    results = {}
    for name, edit in edits.items():
        logits = model(tokens, edit_matrix=None if edit is None else dict.fromkeys(layers, edit))
        results[name] = score_successors(logits, tokens, readers)
    return results


def plot_guesses(axis: plt.Axes, study: dict[str, tuple[Tensor, Tensor]]) -> None:
    """One bar per condition: the right token's mean log-prob with its interval, and how often it was the top guess."""
    for place, (name, (log_probs, is_top)) in enumerate(study.items()):
        mean, low, high = utils.bootstrap_interval(log_probs.mean(dim=1))
        axis.bar(place, mean, width=0.6, color="#d1495b" if name == "content" else "#8d99ae")
        axis.vlines(place, low, high, color="black", lw=1.5)
        axis.text(place, 0.3, f"{int(is_top.sum())} of {is_top.numel()}", ha="center")
    axis.set_xticks(range(len(study)), [name.replace(" ", "\n") for name in study])
    axis.set(xlabel="entries removed", ylabel="mean log-prob of the right token")
    axis.set_ylim(top=1.5)


if MAIN:
    tests.test_shuffle_study(shuffle_study, Mamba2LM, Mamba2Config)
    tests.test_plot_guesses(plot_guesses)

# %%

if MAIN:
    block_tokens = shuffle_blocks(eval_tokens[:, :PERIOD], order=(2, 0, 3, 1))
    readers = t.cat([t.arange(start + 4, start + 9) for start in range(PERIOD, 2 * PERIOD, 10)])
    shuffle_results = shuffle_study(model, block_tokens, PERIOD, readers, MATCHING)
    
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.4), width_ratios=(1, 1, 1.1))
    draw_both_orders(*axes[:2])
    plot_guesses(axes[2], shuffle_results)
    axes[2].set_title("Blocks reordered: which entries does the model need?")
    figure.tight_layout()
    plt.show()
    
    for name, (log_probs, is_top) in shuffle_results.items():
        print("{:>12s}: {:.2f} (95% interval {:.2f} to {:.2f}), top guess {} of {}".format(
            name, *utils.bootstrap_interval(log_probs.mean(dim=1)), int(is_top.sum()), is_top.numel()
        ))
    without_content = lambda matrix: matrix.masked_fill(successor_mask(block_tokens)[:, None], 0)
    edits = [lambda m: remove_diagonal(m, PERIOD - 1, PERIOD), lambda m: remove_same_weight(m, without_content(m)), without_content]
    matrices = [layer_matrices(model.scan_inputs(block_tokens, layer)) for layer in MATCHING]
    removed = [sum(float((m - edit(m))[:, :, PERIOD:].abs().sum() / m[:, :, PERIOD:].abs().sum()) for m in matrices) / len(matrices) for edit in edits]
    print("share of the second copy's weight removed: old distance {:.0%}, same weight {:.0%}, content {:.0%}".format(*removed))

# %%

def shift_keys(inputs: ScanInputs, by: int) -> ScanInputs:
    """File the value of position s under the key of position s - by."""
    seq = inputs.B.shape[1]
    keys = t.zeros_like(inputs.B)
    keys[:, max(by, 0) : seq + min(by, 0)] = inputs.B[:, max(-by, 0) : seq - max(by, 0)]
    return replace(inputs, B=keys)


if MAIN:
    tests.test_shift_keys(shift_keys, ScanInputs)

# %%

if MAIN:
    STEPS = (0, 1, 2, 3)
    copy_readers = t.arange(PERIOD + 4, 2 * PERIOD - max(STEPS))
    fresh_tokens = copy_experiment(my_logits, PERIOD, n_seqs=8, seed=2)["fresh"]["tokens"]
    moves = {
        "keys moved 1 back *": (MATCHING, -1, eval_tokens),
        "untouched": ([], 0, eval_tokens),
        "keys moved 1 on": (MATCHING, 1, eval_tokens),
        "keys moved 2 on": (MATCHING, 2, eval_tokens),
        "1 on, in the 17 other layers": (OTHERS, 1, eval_tokens),
        "1 back, fresh second half *": (MATCHING, -1, fresh_tokens),
    }
    candidates = {}
    for name, (layers, by, sequences) in moves.items():
        logits = model(sequences, edit_inputs=dict.fromkeys(layers, lambda inputs, by=by: shift_keys(inputs, by)))
        candidates[name] = [score_successors(logits, sequences, copy_readers, step) for step in STEPS]
    utils.plot_candidates(candidates, ["the token\njust read", "the next one\n(right)", "one too far", "two too far"])
    (right, _), (too_far, _), (before, _) = candidates["keys moved 1 on"][1], candidates["keys moved 1 on"][2], candidates["untouched"][2]
    print("moved 1 on: 'one too far' beats the right token at {} of {} positions, by {:.2f} on average (95% interval {:.2f} to {:.2f})".format(
        int((too_far > right).sum()), right.numel(), *utils.bootstrap_interval((too_far - right).mean(dim=1))
    ))
    print(f"its probability grows {(too_far - before).mean().exp():.0f} times (geometric mean) or {too_far.exp().mean() / before.exp().mean():.0f} times (ordinary mean)")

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
    print(f"{'320 tokens of':>22s}   step size: first copy   filler   second copy   | left of the first copy")
    for name, filler in fillers.items():
        (first, middle, second), left = utils.steps_and_survival(model, MATCHING, t.cat([first_copy, filler, first_copy], dim=1), PERIOD)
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
    NAMES = {(True, True): "untouched", (False, True): "nothing\nfades", (True, False): "filler\ndoesn't write", (False, False): "neither"}
    cells = {NAMES[key]: utils.bootstrap_interval(study[key]) for key in NAMES}
    for name, (mean, low, high) in cells.items():
        print(f"{name.replace(chr(10), ' '):>21s}: {mean:.2f} (95% interval {low:.2f} to {high:.2f})")

# %%

def take_entries(matrix: Tensor, other: Tensor, gap: slice, written: slice) -> Tensor:
    """`matrix`, except that readers after `gap` see the positions in `written` the way `other` does."""
    mixed = matrix.clone()
    mixed[..., gap.stop :, written] = other[..., gap.stop :, written]
    return mixed


if MAIN:
    tests.test_take_entries(take_entries)

# %%

if MAIN:
    gap_tokens, GAP = t.cat([first_copy, random_filler, first_copy], dim=1), slice(PERIOD, PERIOD + 320)
    
    
    def undo_fade_for(written: slice) -> Tensor:
        """Copy scores when the filler's fades are undone only for what was written at the positions in `written`."""
        unfaded = []  # each layer's matrix as it would be without the filler's fades
    
        def remember(inputs: ScanInputs) -> ScanInputs:
            unfaded.append(layer_matrices(edit_gap(inputs, GAP, fade=False, write=True)))
            return inputs
    
        edit = lambda matrix: take_entries(matrix, unfaded.pop(), GAP, written)
        logits = model(gap_tokens, edit_inputs=dict.fromkeys(MATCHING, remember), edit_matrix=dict.fromkeys(MATCHING, edit))
        return copy_score(logits, gap_tokens, GAP.stop)
    
    
    for name, written in {"first copy\ndoesn't fade": slice(0, PERIOD), "filler\ndoesn't fade": GAP}.items():
        cells[name] = utils.bootstrap_interval(undo_fade_for(written))
        print("{}: {:.2f} (95% interval {:.2f} to {:.2f})".format(name.replace("\n", " "), *cells[name]))
    utils.plot_gaps(GAPS, {name: [utils.bootstrap_interval(row) for row in rows] for name, rows in by_filler.items()}, cells, max(GAPS))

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
        "Q2": Interval("b", points=2),
        "Q3": Ranking("SHUFFLED320 < SHUFFLED160 < RANDOM320 < RANDOM160"),
        "Q4": Interval("a", points=4),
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
    def cut_off(*offsets: int) -> Callable[[Tensor], Tensor]:
        def edit(matrix: Tensor) -> Tensor:
            for offset in offsets:
                matrix = remove_diagonal(matrix, offset, 2 * PERIOD)
            return matrix

        return edit

    def write_twice(inputs: ScanInputs) -> ScanInputs:
        """The second copy is written with the first copy's step sizes. Its fades stay as they are."""
        dt = inputs.dt.clone()
        dt[:, PERIOD : 2 * PERIOD] = inputs.dt[:, :PERIOD]
        return replace(inputs, dt=dt)

    to_first, to_second = 2 * PERIOD - 1, PERIOD - 1
    q4_runs = {
        "untouched": quiz_score(three_copies, 2 * PERIOD),
        "first cut off": quiz_score(three_copies, 2 * PERIOD, MATCHING, edit_matrix=cut_off(to_first)),
        "second cut off": quiz_score(three_copies, 2 * PERIOD, MATCHING, edit_matrix=cut_off(to_second)),
        "both cut off": quiz_score(three_copies, 2 * PERIOD, MATCHING, edit_matrix=cut_off(to_first, to_second)),
        "first cut off, second written like the first": quiz_score(three_copies, 2 * PERIOD, MATCHING, write_twice, cut_off(to_first)),
    }
    q4 = float(q4_runs["first cut off"].mean())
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
        "Q4: third copy": dict(zip(("untouched", "first\ncut", "second\ncut", "both\ncut", "first cut,\n2nd written\nlike 1st"), (float(v.mean()) for v in q4_runs.values()))),
        "Q5: shifted": {name: float(value.mean()) for name, value in q5_runs.items()},
    })

    # The written key must match what these runs produced.
    edges = {"Q1": (0.15, 0.3, 0.45, 0.6), "Q2": (-0.15, 0.15, 0.5, 0.85), "Q4": (-8, -4, -2, -0.5), "Q5": (-12, -8, -4, -1)}
    for question, value in {"Q1": q1, "Q2": q2, "Q4": q4, "Q5": q5}.items():
        letter = "abcde"[sum(value >= edge for edge in edges[question])]
        assert quiz.questions[question].key == letter, f"{question}: the key says {quiz.questions[question].key}, the runs say {letter}"
    q3_key = Ranking.from_values(q3, eps=0.3).key_text
    assert quiz.questions["Q3"].key_text == q3_key, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {q3_key}"
    print("The written key matches the key runs.")

# %%
