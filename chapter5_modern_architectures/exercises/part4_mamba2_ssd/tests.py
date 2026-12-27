"""Tests for 5.4. Each takes your function and checks it against a hand-worked case, a brute-force loop or Transformers."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace

import torch as t


def _close(actual: t.Tensor, expected: t.Tensor, message: str, atol: float = 1e-5) -> None:
    assert isinstance(actual, t.Tensor), f"expected a tensor, got {type(actual).__name__}"
    assert actual.shape == expected.shape, f"{message}\nexpected shape {tuple(expected.shape)}, got {tuple(actual.shape)}"
    error = (actual.detach().double() - expected.double()).abs().max().item() if expected.numel() else 0.0
    assert error <= atol, f"{message}\nlargest difference {error:.2e}, allowed {atol:.0e}"


def _ssd_inputs(seq: int = 11, batch: int = 2, heads: int = 3, head_dim: int = 2, state: int = 5, seed: int = 0):
    generator = t.Generator().manual_seed(seed)
    X = t.randn(batch, seq, heads, head_dim, generator=generator, dtype=t.float64)
    log_decay = -0.02 - 0.5 * t.rand(batch, seq, heads, generator=generator, dtype=t.float64)
    B, C = t.randn(2, batch, seq, state, generator=generator, dtype=t.float64)
    return X, log_decay, B, C


def _loop_matrix(log_decay: t.Tensor, B: t.Tensor, C: t.Tensor) -> t.Tensor:
    """M[t, s] = (C_t . B_s) a_{s+1} ... a_t, one entry at a time."""
    batch, seq, heads = log_decay.shape
    M = t.zeros(batch, heads, seq, seq, dtype=log_decay.dtype)
    for b in range(batch):
        for h in range(heads):
            for reader in range(seq):
                for source in range(reader + 1):
                    fade = math.exp(sum(log_decay[b, step, h].item() for step in range(source + 1, reader + 1)))
                    M[b, h, reader, source] = fade * (C[b, reader] @ B[b, source])
    return M


def _loop_scan(X, log_decay, B, C, initial_state=None, erase_before=()):
    """Outputs and final state from the matrix entries alone, with the state erased before the positions in `erase_before`."""
    batch, seq, heads, head_dim = X.shape
    outputs = t.zeros_like(X)
    state = t.zeros(batch, heads, head_dim, B.shape[-1], dtype=X.dtype) if initial_state is None else initial_state.clone()
    for position in range(seq):
        if position in erase_before:
            state = t.zeros_like(state)
        for h in range(heads):
            for b in range(batch):
                state[b, h] = math.exp(log_decay[b, position, h]) * state[b, h] + t.outer(X[b, position, h], B[b, position])
                outputs[b, position, h] = state[b, h] @ C[b, position]
    return outputs, state


# ---------------------------------------------------------------- Part 1


def test_next_token_log_probs(next_token_log_probs: Callable) -> None:
    logits = t.tensor([[[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 1.0, 1.0], [5.0, 0.0, 0.0]],
                       [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 0.0, 1.0], [0.0, 9.0, 0.0]]])
    tokens = t.tensor([[0, 2, 1, 0], [1, 1, 2, 0]])
    expected = t.zeros(2, 3)
    for row in range(2):
        for position in range(3):
            values = logits[row, position].tolist()
            expected[row, position] = values[tokens[row, position + 1]] - math.log(sum(math.exp(v) for v in values))
    _close(next_token_log_probs(logits, tokens), expected,
           "the logits at position i predict the token at position i + 1; the result is a log-prob per position")
    print("All tests in `test_next_token_log_probs` passed!")


def test_copy_experiment(copy_experiment: Callable) -> None:
    seen = []

    def logits_fn(tokens):
        """Fixed scores for the next token that depend on the current one."""
        seen.append(tokens.clone())
        vocabulary = t.arange(50_288)
        return 2 * t.sin(0.37 * vocabulary + 1.3 * tokens[..., None])

    results = copy_experiment(logits_fn, period=6, n_seqs=3, seed=5)
    assert set(results) == {"repeated", "fresh"}, 'return a dictionary with the keys "repeated" and "fresh"'
    repeated, fresh = results["repeated"]["tokens"], results["fresh"]["tokens"]
    for name, tokens in (("repeated", repeated), ("fresh", fresh)):
        assert tokens.shape == (3, 12), f'"{name}" tokens should have shape [n_seqs, 2 * period] = (3, 12), got {tuple(tokens.shape)}'
        assert int(tokens.min()) >= 100 and int(tokens.max()) < 50_000, "draw tokens from 100 to 49,999"
        assert any(t.equal(tokens, batch) for batch in seen), f'the "{name}" tokens you return are not the ones the model saw'
    assert t.equal(repeated[:, :6], repeated[:, 6:]), 'the second half of "repeated" must be a copy of the first half'
    assert t.equal(repeated[:, :6], fresh[:, :6]), "both conditions must share the same first half, so that only the second half differs"
    state = t.get_rng_state()
    draws = [run["tokens"] for seed in range(12) for run in copy_experiment(logits_fn, period=25, n_seqs=4, seed=seed).values()]
    assert t.equal(t.get_rng_state(), state), "use a `t.Generator` of your own: seeding or drawing from the global one changes every later cell"
    drawn = t.stack(draws)
    assert int(drawn.min()) >= 100 and int(drawn.max()) < 50_000, "draw tokens from 100 to 49,999, not from the whole vocabulary"
    recycled = int(t.isin(fresh[:, 6:], fresh[:, :6]).sum())  # one accidental repeat among 49,900 tokens is possible
    assert recycled <= 1, f'the second half of "fresh" must be new random tokens, but {recycled} of its 18 tokens come from the first half'
    assert len({tuple(row) for row in repeated.tolist()}) == 3, "every sequence needs its own random tokens"
    for name in results:
        tokens = results[name]["tokens"]
        logits = logits_fn(tokens)[:, :-1]
        expected = logits.gather(-1, tokens[:, 1:, None]).squeeze(-1) - logits.logsumexp(-1)
        _close(results[name]["log_probs"], expected, f'"{name}" log-probs should be the log-probs of its own next tokens', 2e-4)
    again = copy_experiment(logits_fn, period=6, n_seqs=3, seed=5)
    other = copy_experiment(logits_fn, period=6, n_seqs=3, seed=6)
    assert t.equal(again["fresh"]["tokens"], fresh), "the same seed must give the same tokens"
    assert not t.equal(other["repeated"]["tokens"], repeated), "a different seed must give different tokens"
    longer = copy_experiment(logits_fn, period=9, n_seqs=2, seed=5)["repeated"]["tokens"]
    assert longer.shape == (2, 18) and t.equal(longer[:, :9], longer[:, 9:]), "`period` and `n_seqs` must be used"
    print("All tests in `test_copy_experiment` passed!")


class _RunningSum(t.nn.Module):
    """A stand-in mixer: output[t] = weight * (decay-weighted sum of the inputs so far)."""

    def __init__(self, decay: float, weight: float):
        super().__init__()
        self.decay, self.weight = decay, weight

    def forward(self, hidden, **kwargs):
        state, outputs = t.zeros_like(hidden[:, 0]), []
        for position in range(hidden.shape[1]):
            state = self.decay * state + hidden[:, position]
            outputs.append(self.weight * state)
        return t.stack(outputs, dim=1)


class _ToyBackboneModel(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = t.nn.Embedding(50, 4)
        with t.no_grad():
            self.embed.weight.copy_(t.randn(50, 4, generator=t.Generator().manual_seed(0)))
        layers = [SimpleNamespace(mixer=_RunningSum(decay, weight)) for decay, weight in ((0.9, 1.0), (0.5, 2.0), (0.2, -1.0))]
        self.backbone = SimpleNamespace(layers=layers)

    def forward(self, tokens):
        hidden = self.embed(tokens)
        self.residuals = []
        for block in self.backbone.layers:
            self.residuals.append(hidden)
            hidden = hidden + block.mixer(hidden, cache=None)
        return hidden


@t.no_grad()
def test_poke_layer(poke_layer: Callable) -> None:
    model = _ToyBackboneModel()
    tokens = t.tensor([[3, 14, 15, 9, 26, 5, 35]])
    for layer, source in ((1, 2), (0, 4), (2, 0)):
        hidden = model.embed(tokens)
        for block in model.backbone.layers[:layer]:
            hidden = hidden + block.mixer(hidden)
        mixer = model.backbone.layers[layer].mixer
        erased = hidden.clone()
        erased[:, source] = 0
        untouched = mixer(hidden)[0]
        expected = (mixer(erased)[0] - untouched).norm(dim=-1) / untouched.norm(dim=-1).mean()
        actual = poke_layer(model, tokens, layer, source)
        assert isinstance(actual, t.Tensor) and actual.shape == (7,), "return one number per position"
        assert float(actual[:source].abs().sum()) == 0.0, "nothing before the erased position can change"
        assert t.equal(model.residuals[layer], hidden), "your hook erased the model's own tensor in place, so the residual stream changed too: edit a clone"
        _close(actual, expected, f"wrong response for layer {layer}, source {source}: compare that mixer's own output with and "
               "without its input at `source`, and divide by the mean norm of the untouched output")
    for block in model.backbone.layers:
        assert not block.mixer._forward_hooks and not block.mixer._forward_pre_hooks, "remove your hooks when you're done"
    print("All tests in `test_poke_layer` passed!")


# ---------------------------------------------------------------- Part 2


def test_segment_sums(segment_sums: Callable) -> None:
    actual = segment_sums(t.tensor([-1.0, -2.0, -4.0], dtype=t.float64))
    inf = t.inf
    expected = t.tensor([[0.0, -inf, -inf], [-2.0, 0.0, -inf], [-6.0, -4.0, 0.0]], dtype=t.float64)
    assert actual.shape == (3, 3), f"[3] in, [3, 3] out; got {tuple(actual.shape)}"
    assert t.equal(actual, expected), (
        f"entry [t, s] sums the steps after s, up to and including t; 0 on the diagonal, -inf above it.\nGot\n{actual}\nexpected\n{expected}"
    )
    batched = -t.rand(2, 3, 6, generator=t.Generator().manual_seed(0), dtype=t.float64)
    result = segment_sums(batched)
    assert result.shape == (2, 3, 6, 6), "leading dimensions must be kept"
    for reader in range(6):
        for source in range(reader + 1):
            _close(result[..., reader, source], batched[..., source + 1 : reader + 1].sum(-1), "wrong sum in a batched input", 1e-12)
    wiped = segment_sums(t.tensor([-1.0, -(2.0**60), -1.0, -0.5], dtype=t.float64))
    assert wiped[2, 1] == -1.0 and wiped[3, 1] == -1.5, (
        "after a step with an enormous fade, the small fades that follow it must survive exactly. "
        "Did you subtract two running totals?"
    )
    print("All tests in `test_segment_sums` passed!")


def test_ssd_matrix(ssd_matrix: Callable) -> None:
    _, log_decay, B, C = _ssd_inputs(seq=5)
    actual = ssd_matrix(log_decay, B, C)
    assert actual.shape == (2, 3, 5, 5), f"expected [batch, heads, seq, seq] = (2, 3, 5, 5), got {tuple(actual.shape)}"
    assert float(actual.triu(1).abs().max()) == 0.0, "a reader can't see positions after its own"
    _close(actual, _loop_matrix(log_decay, B, C),
           "M[t, s] = (C_t . B_s) times the fades after s, up to and including t", 1e-10)
    print("All tests in `test_ssd_matrix` passed!")


def test_ssd_quadratic(ssd_quadratic: Callable) -> None:
    X, log_decay, B, C = _ssd_inputs(seq=5)
    expected = t.einsum("bhts,bshp->bthp", _loop_matrix(log_decay, B, C), X)
    _close(ssd_quadratic(X, log_decay, B, C), expected, "each head's matrix should be applied to that head's own values", 1e-10)
    print("All tests in `test_ssd_quadratic` passed!")


def test_ssd_recurrent(ssd_recurrent: Callable) -> None:
    X, log_decay, B, C = _ssd_inputs(seq=7)
    start = t.randn(2, 3, 2, 5, generator=t.Generator().manual_seed(1), dtype=t.float64)
    before = start.clone()
    for name, initial in (("zero", None), ("a given", start)):
        expected, expected_state = _loop_scan(X, log_decay, B, C, initial)
        outputs, state = ssd_recurrent(X, log_decay, B, C) if initial is None else ssd_recurrent(X, log_decay, B, C, initial)
        _close(outputs, expected, f"wrong outputs from {name} initial state: fade first, then write, then read", 1e-10)
        _close(state, expected_state, f"wrong final state from {name} initial state: return it as it is after the last position", 1e-10)
    assert t.equal(start, before), "don't modify `initial_state` in place"
    print("All tests in `test_ssd_recurrent` passed!")


def _count_torch_calls(ssd_chunked: Callable, inputs: tuple[t.Tensor, ...], chunk_size: int) -> int:
    """How many torch functions and tensor methods one call uses. `segment_sums` counts as one step, however you wrote it."""
    import unittest.mock as mock

    from torch.overrides import TorchFunctionMode

    class Counter(TorchFunctionMode):
        calls = 0

        def __torch_function__(self, function, types, args=(), kwargs=None):
            Counter.calls += 1
            return function(*args, **(kwargs or {}))

    def segment_sums(log_decay):
        seq = log_decay.shape[-1]
        steps = log_decay[..., :, None] * t.ones(seq, seq, dtype=log_decay.dtype).tril(-1)
        return steps.cumsum(-2) + t.full((seq, seq), -t.inf, dtype=log_decay.dtype).triu(1)

    names = getattr(ssd_chunked, "__globals__", {})
    with mock.patch.dict(names, {"segment_sums": segment_sums} if "segment_sums" in names else {}), Counter():
        ssd_chunked(*inputs, chunk_size)
    return Counter.calls


def test_ssd_chunked(ssd_chunked: Callable) -> None:
    from part4_mamba2_ssd.utils import reference_scan

    X, log_decay, B, C = _ssd_inputs(seq=11)
    start = t.randn(2, 3, 2, 5, generator=t.Generator().manual_seed(1), dtype=t.float64)
    for chunk_size in (1, 4, 11, 16):
        for initial in (None, start):
            expected, expected_state = _loop_scan(X, log_decay, B, C, initial)
            outputs, state = ssd_chunked(X, log_decay, B, C, chunk_size, initial)
            where = f"length 11, chunk size {chunk_size}, {'no' if initial is None else 'an'} initial state"
            _close(outputs, expected, f"wrong outputs ({where})", 1e-10)
            _close(state, expected_state, f"wrong final state ({where}): did the padding or the chunk's edges change the fade?", 1e-10)

    # A wiped state: the enormous fade at step 0 must not disturb the small fade at step 1 of the same chunk.
    ones = t.ones(1, 4, 1, dtype=t.float64)
    wiped = t.tensor([-(2.0**60), -1.0, 0.0, 0.0], dtype=t.float64).reshape(1, 4, 1)
    values = t.tensor([1.0, 0.0, 0.0, 0.0], dtype=t.float64).reshape(1, 4, 1, 1)
    _, state = ssd_chunked(values, wiped, ones, ones, 2)
    assert abs(state.item() - math.exp(-1)) < 1e-12, (
        f"a value written just after the state was wiped fades by exp(-1), so {math.exp(-1):.4f} of it should be left at the end; "
        f"got {state.item():.4f}. A fade computed as a difference of two running totals loses this."
    )

    # The gradient must reach all four inputs.
    leaves = [value.clone().requires_grad_() for value in (X, log_decay, B, C)]
    loops = [value.clone().requires_grad_() for value in (X, log_decay, B, C)]
    weights = t.randn(X.shape, generator=t.Generator().manual_seed(2), dtype=t.float64)
    with t.enable_grad():
        (ssd_chunked(*leaves, 4)[0] * weights).sum().backward()
        fades = t.stack([t.stack([loops[1][:, s + 1 : r + 1].sum(1) if s <= r else loops[1][:, 0] * 0 - t.inf for s in range(11)], -1)
                         for r in range(11)], -2).exp()  # [batch, heads, r, s]
        (t.einsum("bhrs,brn,bsn,bshp->brhp", fades, loops[3], loops[2], loops[0]) * weights).sum().backward()
    for name, mine, loop in zip(("X", "log_decay", "B", "C"), leaves, loops):
        assert mine.grad is not None, f"no gradient reaches {name}: don't detach anything, this scan is also used for training"
        _close(mine.grad, loop.grad, f"wrong gradient for {name}", 1e-8)

    outputs, state = ssd_chunked(*(value.float() for value in (X, log_decay, B, C)), 4)
    theirs, their_state = reference_scan(X, log_decay, B, C, 4)
    _close(outputs, theirs, "your outputs differ from Transformers' Mamba-2 scan", 1e-4)
    _close(state, their_state, "your final state differs from Transformers' Mamba-2 scan", 1e-4)

    # Three chunks take the same number of torch calls whether they hold 4 or 16 positions, unless something loops over positions.
    few, many = (_count_torch_calls(ssd_chunked, _ssd_inputs(seq=3 * size), size) for size in (4, 16))
    assert many <= 1.5 * few, (
        f"three chunks of 4 positions take {few} torch calls and three chunks of 16 take {many}, so there is a loop over positions "
        "inside the chunks. The numbers are right, but this is the recurrence again: use the matrix inside a chunk."
    )
    print("All tests in `test_ssd_chunked` passed!")


def test_cut_chunks(ssd_chunked: Callable) -> None:
    X, log_decay, B, C = _ssd_inputs(seq=11)
    start = t.randn(2, 3, 2, 5, generator=t.Generator().manual_seed(1), dtype=t.float64)
    for initial in (None, start):
        for cut, erase_before in (((1,), (4,)), ((2,), (8,)), ((1, 2), (4, 8)), ((0,), (0,)), ((), ())):
            expected, expected_state = _loop_scan(X, log_decay, B, C, initial, erase_before)
            outputs, state = ssd_chunked(X, log_decay, B, C, 4, initial, cut_chunks=cut)
            where = f"cut_chunks={cut}, {'no' if initial is None else 'an'} initial state"
            _close(outputs, expected, f"wrong outputs ({where}): erase the state that arrives at those chunks, and keep "
                   "what is written after that", 1e-10)
            _close(state, expected_state, f"wrong final state ({where}): what was erased must not come back in a later chunk", 1e-10)
    print("All tests in `test_cut_chunks` passed!")


# ---------------------------------------------------------------- Part 3


def _tiny_config(config_cls: type, **changes):
    sizes = dict(vocab_size=30, d_model=6, n_layers=2, d_inner=8, n_heads=2, head_dim=4, d_state=3, d_conv=4, chunk_size=4)
    return config_cls(**(sizes | changes))


@t.no_grad()
def _randomise(module: t.nn.Module, seed: int = 0) -> t.nn.Module:
    generator = t.Generator().manual_seed(seed)
    for name, parameter in module.named_parameters():
        scale, shift = (0.3, -0.5) if name.endswith(("dt_bias", "A_log")) else (0.6, 0.0)
        parameter.copy_(shift + scale * t.randn(parameter.shape, generator=generator))
    return module.eval()


@t.no_grad()
def test_mixer_by_hand(mixer_cls: type, config_cls: type) -> None:
    """Every number of a tiny mixer worked out with plain Python arithmetic."""
    config = _tiny_config(config_cls, d_model=2, d_inner=4, n_heads=2, head_dim=2, d_state=2, d_conv=3)
    mixer = _randomise(mixer_cls(config), seed=4)
    hidden = t.randn(1, 5, 2, generator=t.Generator().manual_seed(9))
    W, conv, bias = mixer.in_proj.weight, mixer.conv1d.weight[:, 0], mixer.conv1d.bias
    silu = lambda v: v / (1 + math.exp(-v))
    raw = [[sum(float(W[row, col] * hidden[0, pos, col]) for col in range(2)) for row in range(14)] for pos in range(5)]
    state = [[[0.0, 0.0], [0.0, 0.0]] for _ in range(2)]
    outputs, mixed, sizes = [], [], []
    for pos in range(5):
        gate, step_sizes = raw[pos][:4], raw[pos][12:]
        xBC = [silu(sum(float(conv[c, k]) * (raw[pos - 2 + k][4 + c] if pos - 2 + k >= 0 else 0.0) for k in range(3)) + float(bias[c]))
               for c in range(8)]
        x, key, query = xBC[:4], xBC[4:6], xBC[6:]
        mixed.append((x, key, query))
        y = []
        sizes.append([math.log1p(math.exp(step_sizes[head] + float(mixer.dt_bias[head]))) for head in range(2)])
        for head in range(2):
            dt = sizes[pos][head]
            fade = math.exp(-math.exp(float(mixer.A_log[head])) * dt)
            for p in range(2):
                for n in range(2):
                    state[head][p][n] = fade * state[head][p][n] + dt * x[2 * head + p] * key[n]
                y.append(sum(state[head][p][n] * query[n] for n in range(2)) + float(mixer.D[head]) * x[2 * head + p])
        gated = [value * silu(g) for value, g in zip(y, gate)]
        scale = math.sqrt(sum(value * value for value in gated) / 4 + config.eps)
        normed = [value * float(w) / scale for value, w in zip(gated, mixer.norm.weight)]
        outputs.append([sum(float(mixer.out_proj.weight[row, i]) * normed[i] for i in range(4)) for row in range(2)])
    inputs = mixer.scan_inputs(hidden)
    _close(inputs.gate[0], t.tensor([row[:4] for row in raw]), "`gate` is the first d_inner numbers of the projection, untouched")
    _close(inputs.X[0].flatten(1), t.tensor([x for x, _, _ in mixed]),
           "`X` should be the first d_inner channels of xBC after the causal convolution and SiLU (not yet multiplied by dt)")
    _close(inputs.B[0], t.tensor([key for _, key, _ in mixed]), "`B` should be the next d_state channels of xBC")
    _close(inputs.C[0], t.tensor([query for _, _, query in mixed]), "`C` should be the last d_state channels of xBC")
    _close(inputs.dt[0], t.tensor(sizes), "`dt` is softplus(raw + dt_bias), one positive step size per head: the bias goes inside the softplus")
    _close(inputs.log_decay, -mixer.A_log.exp() * inputs.dt, "`log_decay` is -A * dt, with A = exp(A_log)")
    _close(mixer(hidden)[0], t.tensor(outputs),
           "`scan_inputs` agrees with the hand computation, so look at `read_out`: skip connection, gate, norm, projection", 1e-4)
    print("All tests in `test_mixer_by_hand` passed!")


@t.no_grad()
def test_mixer_is_causal(mixer_cls: type, config_cls: type) -> None:
    config = _tiny_config(config_cls)
    mixer = _randomise(mixer_cls(config), seed=1)
    hidden = t.randn(2, 9, 6, generator=t.Generator().manual_seed(2))
    changed = hidden.clone()
    changed[:, 5] += 3.0
    before, after = mixer(hidden), mixer(changed)
    assert before.shape == (2, 9, 6), f"expected [batch, seq, d_model] = (2, 9, 6), got {tuple(before.shape)}"
    assert t.equal(before[:, :5], after[:, :5]), "changing position 5 changed an earlier output"
    assert (before[:, 5:] - after[:, 5:]).abs().amax(dim=(0, 2)).min() > 1e-6, "changing position 5 should reach every later position"
    print("All tests in `test_mixer_is_causal` passed!")


@t.no_grad()
def test_mixer_step(mixer_step: Callable, mixer_cls: type, config_cls: type, cache_cls: type) -> None:
    config = _tiny_config(config_cls)
    mixer = _randomise(mixer_cls(config), seed=2)
    hidden = t.randn(2, 9, 6, generator=t.Generator().manual_seed(3))
    expected = mixer(hidden)
    cache = cache_cls(conv=t.zeros(2, 3, mixer.xBC_size), state=t.zeros(2, 2, 4, 3))
    for position in range(9):
        old = (cache.conv.clone(), cache.state.clone())
        output, new = mixer_step(mixer, hidden[:, position], cache)
        assert output.shape == (2, 6), f"one position in, one position out: expected (2, 6), got {tuple(output.shape)}"
        assert new.conv.shape == (2, 3, mixer.xBC_size) and new.state.shape == (2, 2, 4, 3), "the cache must not grow or shrink"
        assert t.equal(cache.conv, old[0]) and t.equal(cache.state, old[1]), "return a new cache; don't modify the old one in place"
        _close(output, expected[:, position], f"position {position} differs from running the whole sequence at once")
        cache = new
    raw = mixer.in_proj(hidden)[:, -3:, config.d_inner : config.d_inner + mixer.xBC_size]
    _close(cache.conv, raw, "`conv` should hold the raw xBC of the last three positions, oldest first")
    print("All tests in `test_mixer_step` passed!")


def _random_scan_inputs(inputs_cls: type, batch: int = 1, seq: int = 12, heads: int = 3, head_dim: int = 4, state: int = 5):
    generator = t.Generator().manual_seed(7)
    dt = 0.05 + t.rand(batch, seq, heads, generator=generator, dtype=t.float64)
    return inputs_cls(
        gate=t.randn(batch, seq, heads * head_dim, generator=generator, dtype=t.float64),
        X=t.randn(batch, seq, heads, head_dim, generator=generator, dtype=t.float64),
        dt=dt,
        log_decay=-t.tensor([0.02, 0.1, 0.4], dtype=t.float64)[:heads] * dt,
        B=t.randn(batch, seq, state, generator=generator, dtype=t.float64),
        C=t.randn(batch, seq, state, generator=generator, dtype=t.float64),
    )


def test_layer_matrices(layer_matrices: Callable, inputs_cls: type) -> None:
    inputs = _random_scan_inputs(inputs_cls, batch=2)
    matrices = layer_matrices(inputs)
    assert matrices.shape == (2, 3, 12, 12), f"expected [batch, heads, seq, seq] = (2, 3, 12, 12), got {tuple(matrices.shape)}"
    expected, _ = _loop_scan(inputs.X * inputs.dt[..., None], inputs.log_decay, inputs.B, inputs.C)
    _close(t.einsum("bhts,bshp->bthp", matrices, inputs.X), expected,
           "applied to the plain X, the matrices should give the scan's output. The scan is fed dt * X", 1e-9)
    print("All tests in `test_layer_matrices` passed!")


# ---------------------------------------------------------------- Part 4


def test_offset_scores(offset_scores: Callable) -> None:
    period, generator = 30, t.Generator().manual_seed(0)
    background = 2.0 + 0.5 * t.randn(4, 60, 60, generator=generator)
    offsets = range(26, 33)

    def expected(match):
        rows = [match[b, reader, :period] for b in range(4) for reader in range(35, 60)]
        pool = t.cat(rows)
        entries = [t.stack([match[b, reader, reader - offset] for b in range(4) for reader in range(35, 60)]) for offset in offsets]
        return t.stack([(values.mean() - pool.mean()) / pool.std() for values in entries])

    planted = background.clone()
    readers = t.arange(30, 60)
    planted[:, readers, readers - 29] += 2.0  # one diagonal
    planted[:, :30] += 50.0  # readers in the first copy don't count
    planted[:, 30:35] -= 50.0  # nor do the first five readers of the second copy
    planted[:, :, 30:] *= 9.0  # and positions written in the second copy aren't background
    scores = offset_scores(planted, period, offsets)
    assert scores.shape == (7,), f"one score per offset: expected (7,), got {tuple(scores.shape)}"
    _close(scores, expected(planted), "scores are off: check which readers you average over, and what counts as background", 0.05)
    assert int(scores.argmax()) == 3, "the planted diagonal is 29 positions back"
    _close(offset_scores(3 * planted + 1, period, offsets), scores, "scaling or shifting `match` must not change a score", 1e-2)
    _close(offset_scores(-planted, period, offsets), -scores, "a negative match must give a negative score", 1e-3)
    print("All tests in `test_offset_scores` passed!")


def test_impulse_response(impulse_response: Callable, inputs_cls: type) -> None:
    inputs = _random_scan_inputs(inputs_cls)
    kept = inputs.X.clone()
    whole = _loop_matrix(inputs.log_decay, inputs.B, inputs.C) * inputs.dt.transpose(1, 2)[:, :, None]
    for head, source, chunk_size in ((1, 2, 6), (0, 3, 4), (2, 7, 6)):
        curves = impulse_response(inputs, head, source, chunk_size)
        assert set(curves) == {"predicted", "measured", "cut"}, 'return the keys "predicted", "measured" and "cut"'
        column = whole[0, head, :, source]
        assert (column < 0).any() and (column > 0).any()
        for name in ("predicted", "measured"):
            _close(curves[name], column, f'"{name}" is wrong for head {head}, source {source}: it should be column `source` of the '
                   "head's matrix, with its sign", 1e-9)
        cut = column.clone()
        if source < chunk_size:
            cut[chunk_size:] = 0  # erased when chunk 1 begins
        _close(curves["cut"], cut, '"cut" should be the same measurement with the state that arrives at chunk 1 erased', 1e-9)
    assert t.equal(inputs.X, kept), "don't modify `inputs.X` in place"

    # "measured" must come from running the scan, so it has to notice when the scan is broken.
    import unittest.mock as mock

    scan = impulse_response.__globals__.get("ssd_chunked")
    if scan is not None:
        halved = lambda *args, **kwargs: (0.5 * scan(*args, **kwargs)[0], None)
        with mock.patch.dict(impulse_response.__globals__, {"ssd_chunked": halved}):
            broken = impulse_response(inputs, 1, 2, 6)
        _close(broken["measured"], 0.5 * whole[0, 1, :, 2], '"measured" should come from running `ssd_chunked`, not from the matrix', 1e-9)
        _close(broken["predicted"], whole[0, 1, :, 2], '"predicted" should come from the matrix, not from running the scan', 1e-9)

        # Every call of this scan answers on its own scale, so a "cut" that reuses the first run gives itself away.
        calls = []

        def rescaled(*args, **kwargs):
            calls.append(None)
            return len(calls) * scan(*args, **kwargs)[0], None

        with mock.patch.dict(impulse_response.__globals__, {"ssd_chunked": rescaled}):
            broken = impulse_response(inputs, 1, 2, 6)
        assert not t.allclose(broken["cut"][2:6], broken["measured"][2:6]), (
            '"cut" should come from a second run of `ssd_chunked` with the state erased, not from the first run with zeros filled in'
        )
    print("All tests in `test_impulse_response` passed!")


def test_remove_diagonal(remove_diagonal: Callable) -> None:
    matrix = 1 + t.rand(2, 3, 10, 10, generator=t.Generator().manual_seed(0))
    kept = matrix.clone()
    for offset, first_reader in ((4, 5), (2, 3), (3, 8)):
        edited = remove_diagonal(matrix, offset, first_reader)
        expected = kept.clone()
        for reader in range(first_reader, 10):
            expected[:, :, reader, reader - offset] = 0
        assert t.equal(matrix, kept), "return a copy; don't modify the matrix in place"
        assert t.equal(edited, expected), (
            f"offset={offset}, first_reader={first_reader}: zero exactly the entries `offset` back from readers `first_reader` and later, in every head"
        )
    print("All tests in `test_remove_diagonal` passed!")


def _without_diagonal(matrix: t.Tensor, offset: int, first_reader: int) -> t.Tensor:
    matrix = matrix.clone()
    for reader in range(first_reader, matrix.shape[-1]):
        matrix[:, :, reader, reader - offset] = 0
    return matrix


def _without_successors(matrix: t.Tensor, tokens: t.Tensor) -> t.Tensor:
    matrix = matrix.clone()
    for b, row in enumerate(tokens.tolist()):
        for reader in range(len(row)):
            for source in range(1, reader + 1):
                if row[source - 1] == row[reader]:
                    matrix[b, :, reader, source] = 0
    return matrix


def _without_same_weight(matrix: t.Tensor, edited: t.Tensor) -> t.Tensor:
    """Entry by entry: spare what `edited` removed, and remove the largest others until as much weight is gone."""
    result = matrix.clone()
    for row, without, out in zip(matrix.flatten(0, 2), edited.flatten(0, 2), result.flatten(0, 2)):
        budget, spent = (row - without).abs().sum().item(), 0.0
        for index in without.abs().argsort(descending=True).tolist():
            if spent >= budget or without[index] == 0:
                break
            spent += without[index].abs().item()
            out[index] = 0
    return result


@t.no_grad()
def test_knockout_study(knockout_study: Callable, lm_cls: type, config_cls: type) -> None:
    config = _tiny_config(config_cls, n_layers=3)
    model = _randomise(lm_cls(config), seed=3)
    period = 9
    first = t.randint(0, 30, (3, period), generator=t.Generator().manual_seed(1))
    tokens = t.cat([first, first], dim=1)

    def score(logits):
        log_probs = logits.log_softmax(-1)
        return t.stack([t.stack([log_probs[b, i, tokens[b, i + 1]] for i in range(period + 4, 2 * period - 1)]).mean() for b in range(3)])

    def diagonal(matrix):
        return _without_diagonal(matrix, period - 1, period)

    layers = [2, 0]
    result = knockout_study(model, tokens, period, layers)
    assert set(result) == {"diagonal", "control"}, 'return the keys "diagonal" and "control"'
    for name, edit, what in (
        ("diagonal", diagonal, f"remove the diagonal {period - 1} back"),
        ("control", lambda matrix: _without_same_weight(matrix, diagonal(matrix)), "keep that diagonal and remove the same weight elsewhere"),
    ):
        expected = t.stack([score(model(tokens, edit_matrix={layer: edit})) - score(model(tokens)) for layer in layers])
        assert expected.abs().max() > 1e-4
        _close(result[name], expected, f'"{name}": for one layer at a time, {what}, and subtract the untouched copy score of the same sequence')
    print("All tests in `test_knockout_study` passed!")


def test_shift_keys(shift_keys: Callable, inputs_cls: type) -> None:
    inputs = _random_scan_inputs(inputs_cls, batch=2)
    kept = {name: getattr(inputs, name).clone() for name in ("gate", "X", "dt", "log_decay", "B", "C")}
    for by in (1, 3, -1, -2, 0):
        shifted = shift_keys(inputs, by)
        expected = t.zeros_like(kept["B"])
        for position in range(12):
            if 0 <= position - by < 12:
                expected[:, position] = kept["B"][:, position - by]
        _close(shifted.B, expected, f"by={by}: position s should hold the key that was at s - by, and zeros where s - by lies outside the sequence", 0)
        for name in ("gate", "X", "dt", "log_decay", "C"):
            assert t.equal(getattr(shifted, name), kept[name]), f"`{name}` must stay as it was: only the keys move"
    assert t.equal(inputs.B, kept["B"]), "return new inputs; don't modify the old ones in place"
    print("All tests in `test_shift_keys` passed!")


def test_successor_mask(successor_mask: Callable) -> None:
    mask = successor_mask(t.tensor([[7, 8, 9, 8, 7]]))
    assert isinstance(mask, t.Tensor) and mask.dtype == t.bool, "return a boolean tensor"
    assert mask.shape == (1, 5, 5), f"expected shape [batch, seq, seq] = (1, 5, 5), got {tuple(mask.shape)}"
    found = {tuple(entry) for entry in mask[0].nonzero().tolist()}
    # The second 8 (position 3) looks at what followed the first 8: position 2. The second 7 (position 4) looks at position 1.
    assert found == {(3, 2), (4, 1)}, f"for the tokens 7 8 9 8 7 the true entries [t, s] are (3, 2) and (4, 1), got {sorted(found)}"
    tokens = t.randint(0, 4, (3, 12), generator=t.Generator().manual_seed(0))
    expected = t.zeros(3, 12, 12, dtype=t.bool)
    for b in range(3):
        for reader in range(12):
            for source in range(1, reader + 1):
                expected[b, reader, source] = tokens[b, source - 1] == tokens[b, reader]
    assert t.equal(successor_mask(tokens), expected), "true where s <= t and tokens[s - 1] == tokens[t], separately for every sequence"
    print("All tests in `test_successor_mask` passed!")


@t.no_grad()
def test_shuffle_study(shuffle_study: Callable, lm_cls: type, config_cls: type) -> None:
    config = _tiny_config(config_cls, n_layers=3)
    model = _randomise(lm_cls(config), seed=3)
    first = t.stack([t.randperm(30, generator=t.Generator().manual_seed(seed))[:9] for seed in range(3)])
    tokens = t.cat([first, first.unflatten(1, (3, 3))[:, [2, 0, 1]].flatten(1)], dim=1)
    readers, layers = t.tensor([10, 13, 16]), [2, 0]

    def content(matrix):
        return _without_successors(matrix, tokens)

    edits = {
        "untouched": (lambda matrix: matrix, "no edit"),
        "old distance": (lambda matrix: _without_diagonal(matrix, 8, 9), "the diagonal `period - 1` back, for readers in the second copy"),
        "same weight": (lambda matrix: _without_same_weight(matrix, content(matrix)), "spare the successor entries, remove the same weight elsewhere"),
        "content": (content, "the entries of `successor_mask`"),
    }
    results = shuffle_study(model, tokens, 9, readers, layers)
    assert set(results) == set(edits), f"return the keys {list(edits)}"
    seen = []
    for name, (edit, what) in edits.items():
        log_probs = model(tokens, edit_matrix=dict.fromkeys(layers, edit)).log_softmax(-1)
        expected = t.stack([t.stack([log_probs[b, r, tokens[b, r + 1]] for r in readers]) for b in range(3)])
        top = t.stack([t.stack([log_probs[b, r].argmax() == tokens[b, r + 1] for r in readers]) for b in range(3)])
        assert all((expected - other).abs().max() > 1e-4 for other in seen)
        seen.append(expected)
        assert len(results[name]) == 2, f'"{name}" should hold what `score_successors` returns: the log-probs and whether they are the top guess'
        _close(results[name][0], expected, f'"{name}": {what}, in all of `layers` at once, scored at `readers`', 1e-4)
        assert t.equal(results[name][1], top), f'"{name}": the top guesses are not those of the edited model'
    print("All tests in `test_shuffle_study` passed!")


def _circle_centers(axis) -> set[tuple[int, int]]:
    """(written, reading) positions of every marker on an axis: `scatter`, `plot` with markers, or circle patches."""
    from matplotlib.patches import Circle

    points = [tuple(patch.center) for patch in axis.patches if isinstance(patch, Circle)]
    for collection in axis.collections:
        if collection.get_array() is None and len(collection.get_offsets()):
            points += [tuple(point) for point in collection.get_offsets()]
    for line in axis.lines:
        if line.get_marker() not in (None, "None", "", " "):
            points += [tuple(point) for point in line.get_xydata()]
    return {(math.floor(float(x) + 1e-6), math.floor(float(y) + 1e-6)) for x, y in points}


def test_plot_lookup(plot_lookup: Callable) -> None:
    import matplotlib.pyplot as plt

    matrix = t.randn(9, 9, generator=t.Generator().manual_seed(0)).tril()
    targets = t.zeros(9, 9, dtype=t.bool)
    where = [(4, 1), (7, 2), (8, 6)]  # (reading, written)
    for reader, written in where:
        targets[reader, written] = True
    figure, (axis, other) = plt.subplots(1, 2)
    try:
        plt.sca(other)
        plot_lookup(axis, matrix, targets, "a title")
        assert not other.images and not other.collections, "draw on the axis you were given, not on the current one"
        heatmap = [t.as_tensor(image.get_array().copy()) for image in axis.images] + [
            t.as_tensor(mesh.get_array().copy()).reshape(9, 9) for mesh in axis.collections if mesh.get_array() is not None
        ]
        assert any(drawn.shape == (9, 9) and t.allclose(drawn.float(), matrix.abs()) for drawn in heatmap), (
            "show the absolute values of the matrix, reading position on the vertical axis (`utils.show_matrix` does that)"
        )
        circles = _circle_centers(axis)
        assert circles == {(written, reader) for reader, written in where}, (
            f"`targets` is true at [t, s] = {where}, so the circles belong at x = s, y = t; yours are at (x, y) = {sorted(circles)}"
        )
    finally:
        plt.close("all")
    print("All tests in `test_plot_lookup` passed!")


def test_plot_guesses(plot_guesses: Callable) -> None:
    """The bars may be upright or horizontal, and the intervals may come from `vlines`, `hlines`, `plot` or error bars."""
    import matplotlib.pyplot as plt
    from matplotlib.container import BarContainer

    from part4_mamba2_ssd.utils import bootstrap_interval

    generator = t.Generator().manual_seed(0)
    study = {name: (-5 * t.rand(6, 4, generator=generator) - 1, t.rand(6, 4, generator=generator) < 0.5) for name in ("one", "two", "three")}
    figure, axis = plt.subplots()
    try:
        plot_guesses(axis, study)
        bars = [(bar, box.orientation == "horizontal") for box in axis.containers if isinstance(box, BarContainer) for bar in box]
        assert len(bars) == 3, f"three conditions make three bars, got {len(bars)}"
        lying = bars[0][1]
        start = (lambda bar: (bar.get_y(), bar.get_height())) if lying else (lambda bar: (bar.get_x(), bar.get_width()))
        bars = sorted((bar for bar, _ in bars), key=lambda bar: start(bar)[0])
        stats = t.tensor([bootstrap_interval(values.mean(1)) for values, _ in study.values()], dtype=t.float64)
        ends = t.tensor([bar.get_width() if lying else bar.get_height() for bar in bars], dtype=t.float64)
        in_order = [t.allclose(ends, order, atol=1e-4) for order in (stats[:, 0], stats[:, 0].flip(0))]  # barh is often drawn top to bottom
        assert any(in_order), "the bars should be the mean log-probs, in the order of `study`"
        lines = [t.as_tensor(line.get_xydata().copy(), dtype=t.float64) for line in axis.lines]
        lines += [t.as_tensor(part.copy(), dtype=t.float64) for lot in axis.collections if hasattr(lot, "get_segments") for part in lot.get_segments()]
        across, along = (1, 0) if lying else (0, 1)
        rows = list(zip(study, stats.tolist()))
        for bar, (name, (_, low, high)) in zip(bars, rows if in_order[0] else rows[::-1]):
            first, width = start(bar)
            allowed = 0.15 * (high - low)  # your bootstrap may use other random picks
            assert any(
                len(line) > 1 and (line[:, across] >= first).all() and (line[:, across] <= first + width).all()
                and abs(line[:, along].min() - low) < allowed and abs(line[:, along].max() - high) < allowed for line in lines
            ), f'the bar of "{name}" needs its 95% interval over sequences, from {low:.2f} to {high:.2f}: average each sequence first'
    finally:
        plt.close("all")
    print("All tests in `test_plot_guesses` passed!")


# ---------------------------------------------------------------- Part 5


def test_edit_gap(edit_gap: Callable, inputs_cls: type) -> None:
    inputs = _random_scan_inputs(inputs_cls, batch=2)
    kept = {name: getattr(inputs, name).clone() for name in ("gate", "X", "dt", "log_decay", "B", "C")}
    gap = slice(4, 9)
    start = t.randn(2, 3, 4, 5, generator=t.Generator().manual_seed(1), dtype=t.float64)

    def state_after_gap(source, fade, write):
        state = start.clone()
        for position in range(4, 9):
            if fade:
                state = kept["log_decay"][:, position].exp()[..., None, None] * state
            if write:
                state = state + t.einsum("bhp,bh,bn->bhpn", kept["X"][:, position], kept["dt"][:, position], kept["B"][:, position])
        return state

    for fade in (True, False):
        for write in (True, False):
            edited = edit_gap(inputs, gap, fade, write)
            _, state = _loop_scan((edited.X * edited.dt[..., None])[:, gap], edited.log_decay[:, gap], edited.B[:, gap], edited.C[:, gap], start)
            _close(state, state_after_gap(inputs, fade, write), f"wrong state after the gap for fade={fade}, write={write}", 1e-9)
            assert t.equal(edited.X, kept["X"]), "`X` also feeds the skip connection, so leave it alone"
            assert t.equal(edited.gate, kept["gate"]) and t.equal(edited.C, kept["C"]), "`gate` and `C` must stay as they were"
            for name in ("log_decay", "B", "dt"):
                old, new = kept[name], getattr(edited, name)
                assert t.equal(new[:, :4], old[:, :4]) and t.equal(new[:, 9:], old[:, 9:]), f"`{name}` changed outside the gap"
    for name, value in kept.items():
        assert t.equal(getattr(inputs, name), value), "return new inputs; don't modify the old ones in place"
    print("All tests in `test_edit_gap` passed!")


@t.no_grad()
def test_gap_study(gap_study: Callable, lm_cls: type, config_cls: type) -> None:
    config = _tiny_config(config_cls, n_layers=3)
    model = _randomise(lm_cls(config), seed=5)
    generator = t.Generator().manual_seed(2)
    first, filler = t.randint(0, 30, (3, 8), generator=generator), t.randint(0, 30, (3, 5), generator=generator)
    tokens = t.cat([first, filler, first], dim=1)
    result = gap_study(model, first, filler, [0, 2])
    assert set(result) == {(True, True), (True, False), (False, True), (False, False)}, "use the keys (fade, write)"

    def edit(fade, write):
        def apply(inputs):
            log_decay, keys = inputs.log_decay.clone(), inputs.B.clone()
            log_decay[:, 8:13] *= float(fade)
            keys[:, 8:13] *= float(write)
            return type(inputs)(inputs.gate, inputs.X, inputs.dt, log_decay, keys, inputs.C)
        return apply

    for (fade, write), scores in result.items():
        log_probs = model(tokens, edit_inputs={0: edit(fade, write), 2: edit(fade, write)}).log_softmax(-1)
        expected = t.stack([t.stack([log_probs[b, i, tokens[b, i + 1]] for i in range(17, 20)]).mean() for b in range(3)])
        _close(scores, expected, f"wrong copy score for fade={fade}, write={write}: edit the filler's positions in every layer of `layers` "
               "at once, and score the second copy only")
    spread = t.stack(list(result.values()))
    assert (spread[0] - spread[1:]).abs().amax(dim=1).min() > 1e-5
    print("All tests in `test_gap_study` passed!")


def test_take_entries(take_entries: Callable) -> None:
    generator = t.Generator().manual_seed(0)
    matrix, other = t.randn(2, 2, 3, 10, 10, generator=generator).tril()
    kept = matrix.clone(), other.clone()
    gap = slice(3, 7)
    for written in (slice(0, 3), gap):
        expected = matrix.clone()
        for reader in range(7, 10):
            for position in range(written.start, written.stop):
                expected[:, :, reader, position] = other[:, :, reader, position]
        mixed = take_entries(matrix, other, gap, written)
        assert t.equal(matrix, kept[0]) and t.equal(other, kept[1]), "return a copy; don't modify the matrices in place"
        assert t.equal(mixed, expected), (
            f"gap={gap}, written={written}: only readers from position {gap.stop} on, and only the columns in `written`, come from `other`"
        )
    print("All tests in `test_take_entries` passed!")
