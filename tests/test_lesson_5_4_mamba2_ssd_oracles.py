"""5.4 Mamba-2 and SSD: the exercise tests accept correct answers and reject plausible wrong ones (tiny CPU fixtures)."""

from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "chapter5_modern_architectures" / "exercises"
if str(EXERCISES) not in sys.path:
    sys.path.append(str(EXERCISES))

S = importlib.import_module("part4_mamba2_ssd.solutions")
T = importlib.import_module("part4_mamba2_ssd.tests")
FIXTURES = {
    "mixer_cls": S.Mamba2Mixer, "config_cls": S.Mamba2Config, "lm_cls": S.Mamba2LM, "inputs_cls": S.ScanInputs,
    "cache_cls": S.MixerCache,
}


@pytest.fixture(autouse=True)
def _four_threads():
    before = t.get_num_threads()
    t.set_num_threads(min(4, before))
    yield
    t.set_num_threads(before)


def run(test_name: str, answer=None) -> None:
    """Call one lesson test on `answer` (default: the solution), filling in the lesson's own classes."""
    test = getattr(T, test_name)
    names = list(inspect.signature(test).parameters)
    values = [FIXTURES[name] if name in FIXTURES else getattr(S, name) for name in names]
    if answer is not None:
        values[0] = answer
    test(*values)


ALL_TESTS = [name for name, _ in inspect.getmembers(T, inspect.isfunction) if name.startswith("test_")]


@pytest.mark.parametrize("name", ALL_TESTS)
def test_solutions_pass(name):
    run(name)


def test_every_lesson_test_is_called_in_the_notebook():
    source = (EXERCISES / "part4_mamba2_ssd" / "solutions.py").read_text()
    missing = [name for name in ALL_TESTS if f"tests.{name}(" not in source]
    assert not missing


# ---------------------------------------------------------------- correct alternatives


def alt_segment_sums(log_decay):
    rows, row = [], None
    for step in range(log_decay.shape[-1]):
        seq = log_decay.shape[-1]
        if row is None:
            row = t.full((*log_decay.shape[:-1], seq), -t.inf, dtype=log_decay.dtype)
        row = row + log_decay[..., step, None]
        row = row.clone()
        row[..., step] = 0.0
        rows.append(row)
    return t.stack(rows, dim=-2)


def alt_chunked(X, log_decay, B, C, chunk_size, initial_state=None, cut_chunks=()):
    """One chunk at a time, without padding: a small matrix for what the chunk wrote, a carried state for the rest."""
    state = X.new_zeros(X.shape[0], X.shape[2], X.shape[3], B.shape[-1]) if initial_state is None else initial_state
    outputs = []
    for chunk, part in enumerate(t.arange(X.shape[1]).split(chunk_size)):
        x, a, b, c = X[:, part], log_decay[:, part], B[:, part], C[:, part]
        if chunk in cut_chunks:
            state = state * 0
        arriving = a.cumsum(1).exp()
        to_end = S.segment_sums(a.mT)[:, :, -1].exp()
        outputs.append(S.ssd_quadratic(x, a, b, c) + t.einsum("bqh,bhpn,bqn->bqhp", arriving, state, c))
        state = arriving[:, -1, :, None, None] * state + t.einsum("bhk,bkhp,bkn->bhpn", to_end, x, b)
    return t.cat(outputs, dim=1), state


def chunked_by_recurrence(X, log_decay, B, C, chunk_size, initial_state=None, cut_chunks=()):
    """Right numbers, wrong algorithm: a loop over positions inside every chunk."""
    state = X.new_zeros(X.shape[0], X.shape[2], X.shape[3], B.shape[-1]) if initial_state is None else initial_state
    outputs = []
    for chunk, start in enumerate(range(0, X.shape[1], chunk_size)):
        if chunk in cut_chunks:
            state = t.zeros_like(state)
        part = slice(start, start + chunk_size)
        out, state = S.ssd_recurrent(X[:, part], log_decay[:, part], B[:, part], C[:, part], state)
        outputs.append(out)
    return t.cat(outputs, dim=1), state


def cuts_only_with_initial_state(X, log_decay, B, C, chunk_size, initial_state=None, cut_chunks=()):
    return S.ssd_chunked(X, log_decay, B, C, chunk_size, initial_state, () if initial_state is None else cut_chunks)


def alt_plot_lookup(axis, matrix, targets, title):
    """Cells drawn by hand from their corners, and circles as patches at the cells' centers."""
    axis.pcolormesh(matrix.abs())
    for reader, written in targets.nonzero().tolist():
        axis.add_patch(S.plt.Circle((written + 0.5, reader + 0.5), 0.8, fill=False))


def alt_plot_lookup_markers(axis, matrix, targets, title):
    axis.imshow(matrix.abs())
    axis.plot(*targets.nonzero().T.flip(0), "o", mfc="none")


def _guess_stats(study):
    stats = t.tensor([S.utils.bootstrap_interval(values.mean(1)) for values, _ in study.values()])
    return stats[:, 0], t.stack([stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]]).numpy()


def alt_plot_guesses(axis, study):
    """All bars in one call, matplotlib's error bars, and a shaded band behind them."""
    mean, error = _guess_stats(study)
    axis.axhspan(-1, 0, alpha=0.2)
    axis.bar(list(study), mean, yerr=error)


def alt_plot_guesses_lying(axis, study):
    """Horizontal bars, first condition at the top."""
    mean, error = _guess_stats(study)
    axis.barh(range(len(study))[::-1], mean, xerr=error)


def alt_edit_gap(inputs, gap, fade, write):
    """Writing can also be switched off after the step size is turned into a fade: set dt to zero."""
    dt, log_decay = inputs.dt.clone(), inputs.log_decay.clone()
    if not write:
        dt[:, gap] = 0
    if not fade:
        log_decay[:, gap] = 0
    return replace(inputs, dt=dt, log_decay=log_decay)


def alt_impulse(inputs, head, source, chunk_size):
    nudged = inputs.X.clone()
    nudged[0, source, head] *= 2
    curves = {"predicted": S.ssd_matrix(inputs.log_decay, inputs.B, inputs.C)[0, head, :, source] * inputs.dt[0, source, head]}
    v = inputs.X[0, source, head]
    largest = v.abs().argmax()
    for name, cut in (("measured", ()), ("cut", [1])):
        scan = lambda X: S.ssd_chunked(X * inputs.dt[..., None], inputs.log_decay, inputs.B, inputs.C, chunk_size, cut_chunks=cut)[0]
        curves[name] = (scan(nudged) - scan(inputs.X))[0, :, head, largest] / v[largest]
    return curves


@pytest.mark.parametrize("test_name,answer", [
    ("test_segment_sums", alt_segment_sums),
    ("test_ssd_chunked", alt_chunked),
    ("test_cut_chunks", alt_chunked),
    ("test_edit_gap", alt_edit_gap),
    ("test_impulse_response", alt_impulse),
    ("test_plot_lookup", alt_plot_lookup),
    ("test_plot_lookup", alt_plot_lookup_markers),
    ("test_plot_guesses", alt_plot_guesses),
    ("test_plot_guesses", alt_plot_guesses_lying),
])
def test_other_correct_answers_pass(test_name, answer):
    run(test_name, answer)


# ---------------------------------------------------------------- plausible wrong answers


def log_probs_unshifted(logits, tokens):
    return logits.log_softmax(-1).gather(-1, tokens[..., None]).squeeze(-1)[:, 1:]


def log_probs_raw_logits(logits, tokens):
    return logits[:, :-1].gather(-1, tokens[:, 1:, None]).squeeze(-1)


def log_probs_over_positions(logits, tokens):
    return logits[:, :-1].log_softmax(1).gather(-1, tokens[:, 1:, None]).squeeze(-1)


def log_probs_first_sequence(logits, tokens):
    return S.next_token_log_probs(logits, tokens)[:1].expand(len(tokens), -1)


def copy_variant(*, whole_vocabulary=False, global_seed=False, recycled=False, same_sequence=False, fresh_first=False, ignore_seed=False, swap=False, one_run=False):
    def answer(logits_fn, period, n_seqs, seed):
        generator = t.manual_seed(seed) if global_seed else t.Generator().manual_seed(0 if ignore_seed else seed)
        low, high = (0, 50_288) if whole_vocabulary else (100, 50_000)
        first = t.randint(low, high, (1 if same_sequence else n_seqs, period), generator=generator).expand(n_seqs, -1)
        new = t.randint(low, high, (n_seqs, period), generator=generator)
        halves = {"repeated": (first, first), "fresh": (new, new.roll(1, 0)) if fresh_first else (first, new)}
        if recycled:
            halves["fresh"] = (first, first.roll(1, 1))
        if swap:
            halves = {"repeated": halves["fresh"], "fresh": halves["repeated"]}
        results = {}
        for name, pair in halves.items():
            tokens = t.cat(pair, dim=1)
            results[name] = {"tokens": tokens, "log_probs": S.next_token_log_probs(logits_fn(tokens), tokens)}
        if one_run:
            results["fresh"]["log_probs"] = results["repeated"]["log_probs"]
        return results
    return answer


def poke_variant(*, layer_of=lambda layer: layer, positions=lambda s: s, norm=True, whole_model=False, keep_hooks=False, scale=1.0):
    def answer(model, tokens, layer, source):
        mixer = model.backbone.layers[layer_of(layer)].mixer
        outputs = []

        def erase(module, args):
            hidden = args[0].clone()
            hidden[:, positions(source)] = 0
            return (hidden, *args[1:])

        hook = mixer.register_forward_hook(lambda m, a, out: outputs.append(out[0].clone()))
        result = model(tokens)
        eraser = mixer.register_forward_pre_hook(erase)
        poked = model(tokens)
        if not keep_hooks:
            hook.remove()
            eraser.remove()
        if whole_model:
            outputs = [result[0], poked[0]]
        change = (outputs[1] - outputs[0]).norm(dim=-1)
        return scale * change / outputs[0].norm(dim=-1).mean() if norm else change
    return answer


def segsum_difference(log_decay):
    total = log_decay.cumsum(-1)
    seq = log_decay.shape[-1]
    return (total[..., :, None] - total[..., None, :]).masked_fill(t.ones(seq, seq).triu(1).bool(), -t.inf)


def segsum_includes_source(log_decay):
    seq = log_decay.shape[-1]
    return S.segment_sums(log_decay) + log_decay[..., None, :].expand(*log_decay.shape[:-1], seq, seq)


def segsum_zero_above(log_decay):
    return S.segment_sums(log_decay).nan_to_num(neginf=0.0)


def segsum_transposed(log_decay):
    return S.segment_sums(log_decay).transpose(-1, -2)


def matrix_variant(kind):
    def answer(log_decay, B, C):
        fade = S.segment_sums(log_decay.transpose(1, 2)).exp()
        match = t.einsum("btn,bsn->bts", C, B)
        if kind == "swapped":
            match = t.einsum("btn,bsn->bts", B, C)
        if kind == "no fade":
            fade = (fade > 0).to(fade.dtype)
        if kind == "first head":
            fade = fade[:, :1].expand_as(fade)
        if kind == "absolute":
            match = match.abs()
        if kind == "not masked":
            return (S.segment_sums(log_decay.transpose(1, 2)).nan_to_num(neginf=0.0)).exp() * match[:, None]
        return fade * match[:, None]
    return answer


def quadratic_transposed(X, log_decay, B, C):
    return t.einsum("bhts,bthp->bshp", S.ssd_matrix(log_decay, B, C), X)


def quadratic_one_head(X, log_decay, B, C):
    return t.einsum("bts,bshp->bthp", S.ssd_matrix(log_decay, B, C)[:, 0], X)


def quadratic_softmax(X, log_decay, B, C):
    M = S.ssd_matrix(log_decay, B, C)
    return t.einsum("bhts,bshp->bthp", M / M.sum(-1, keepdim=True), X)


def recurrent_variant(kind):
    def answer(X, log_decay, B, C, initial_state=None):
        state = X.new_zeros(X.shape[0], X.shape[2], X.shape[3], B.shape[-1])
        if initial_state is not None and kind != "ignores start":
            state = initial_state
        outputs, previous = [], state
        for i in range(X.shape[1]):
            fade = log_decay[:, i].exp()[..., None, None]
            write = t.einsum("bhp,bn->bhpn", X[:, i], B[:, i])
            if kind == "reads first":
                outputs.append(t.einsum("bhpn,bn->bhp", fade * state, C[:, i]))
            previous = state
            state = fade * (state + write) if kind == "fades the write" else fade * state + write
            if kind != "reads first":
                outputs.append(t.einsum("bhpn,bn->bhp", state, C[:, i]))
        return t.stack(outputs, 1), previous if kind == "old state" else state
    return answer


def chunked_variant(kind):
    def answer(X, log_decay, B, C, chunk_size, initial_state=None, cut_chunks=()):
        seq = X.shape[1]
        pad = -seq % chunk_size
        pad_value = -1.0 if kind == "padding fades" else 0.0
        if kind == "detached":
            B = B.detach()
        Xc = F.pad(X, (0, 0, 0, 0, 0, pad)).unflatten(1, (-1, chunk_size))
        A = F.pad(log_decay, (0, 0, 0, pad), value=pad_value).unflatten(1, (-1, chunk_size)).permute(0, 3, 1, 2)
        Bc, Cc = (F.pad(v, (0, 0, 0, pad)).unflatten(1, (-1, chunk_size)) for v in (B, C))
        inside, total = S.segment_sums(A).exp(), A.cumsum(-1)
        outputs = t.einsum("bhcqk,bckhp->bcqhp", inside * t.einsum("bcqn,bckn->bcqk", Cc, Bc)[:, None], Xc)
        to_end = (total[..., -1:] - total).exp() if kind == "running totals" else inside[..., -1, :]
        if kind == "swapped fades":
            to_end = total.exp()
        writes = t.einsum("bhck,bckhp,bckn->bchpn", to_end, Xc, Bc)
        arriving = inside[..., :, 0] if kind == "first fade missing" else total.exp()
        state = X.new_zeros(*writes[:, 0].shape) if initial_state is None else initial_state
        carried = []
        for c in range(Xc.shape[1]):
            seen = state
            if c in cut_chunks and kind != "ignores cut":
                seen = t.zeros_like(state)
                if kind != "cut returns later":
                    state = seen
            if kind == "cuts everything after" and cut_chunks and c >= min(cut_chunks):
                seen = state = t.zeros_like(state)
            carried.append(t.einsum("bqn,bhpn,bhq->bqhp", Cc[:, c], seen, arriving[:, :, c]))
            state = arriving[:, :, c, -1, None, None] * state + writes[:, c]
        return (outputs + t.stack(carried, 1)).flatten(1, 2)[:, :seq], state
    return answer


class MixerCentred(S.Mamba2Mixer):
    """A convolution padded on both sides sees the future."""

    def scan_inputs(self, hidden):
        config = self.config
        gate, xBC, raw = self.in_proj(hidden).split([config.d_inner, self.xBC_size, config.n_heads], -1)
        left = (config.d_conv - 1) // 2
        xBC = F.silu(self.conv1d(F.pad(xBC.mT, (left, config.d_conv - 1 - left)))).mT
        X, B, C = xBC.split([config.d_inner, config.d_state, config.d_state], -1)
        dt = F.softplus(raw + self.dt_bias)
        return S.ScanInputs(gate, X.unflatten(-1, (config.n_heads, -1)), dt, -self.A_log.exp() * dt, B, C)


def mixer_variant(kind):
    class Wrong(S.Mamba2Mixer):
        def scan_inputs(self, hidden):
            inputs = super().scan_inputs(hidden)
            if kind == "B and C swapped":
                inputs = replace(inputs, B=inputs.C, C=inputs.B)
            if kind == "dt already in X":
                inputs = replace(inputs, X=inputs.X * inputs.dt[..., None])
            if kind == "bias outside the softplus":
                raw_dt = self.in_proj(hidden)[..., -self.config.n_heads :]
                dt = F.softplus(raw_dt) + self.dt_bias
                inputs = replace(inputs, dt=dt, log_decay=-self.A_log.exp() * dt)
            if kind == "positive A":
                inputs = replace(inputs, log_decay=-inputs.log_decay)
            if kind == "A_log not exponentiated":
                inputs = replace(inputs, log_decay=-self.A_log * inputs.dt)
            return inputs

        def read_out(self, Y, inputs):
            if kind == "no skip":
                return self.out_proj(self.norm(Y.flatten(2) * F.silu(inputs.gate)))
            Y = (Y + self.D[:, None] * inputs.X).flatten(2)
            if kind == "norm before gate":
                return self.out_proj(self.norm(Y) * F.silu(inputs.gate))
            if kind == "sigmoid gate":
                return self.out_proj(self.norm(Y * inputs.gate.sigmoid()))
            return self.out_proj(self.norm(Y * F.silu(inputs.gate)))
    return Wrong


def step_variant(kind):
    def answer(mixer, hidden, cache):
        config = mixer.config
        gate, xBC, raw = mixer.in_proj(hidden).split([config.d_inner, mixer.xBC_size, config.n_heads], -1)
        window = t.cat([cache.conv, xBC[:, None]], 1)
        if kind == "reversed window":
            window = window.flip(1)
        mixed = F.silu(t.einsum("bkc,ck->bc", window, mixer.conv1d.weight[:, 0]) + mixer.conv1d.bias)
        X, B, C = mixed.split([config.d_inner, config.d_state, config.d_state], -1)
        X = X.unflatten(-1, (config.n_heads, -1))
        dt = F.softplus(raw + mixer.dt_bias)
        log_decay = -mixer.A_log.exp() * dt
        write = t.einsum("bhp,bn->bhpn", X * dt[..., None], B)
        state = log_decay.exp()[..., None, None] * cache.state + write
        read = cache.state if kind == "reads old state" else state
        inputs = S.ScanInputs(*(v[:, None] for v in (gate, X, dt, log_decay, B, C)))
        output = mixer.read_out(t.einsum("bhpn,bn->bhp", read, C)[:, None], inputs)[:, 0]
        if kind == "in place":
            cache.state.copy_(state)
        conv = {"oldest kept": window[:, :-1], "mixed cached": t.cat([cache.conv[:, 1:], mixed[:, None]], 1)}.get(kind, window[:, 1:])
        return output, S.MixerCache(conv, state)
    return answer


def scores_variant(kind):
    def answer(match, period, offsets):
        if kind == "absolute":
            match = match.abs()
        first = {"all readers": period, "whole sequence": 0}.get(kind, period + 5)
        readers = t.arange(first, 2 * period)
        background = match[:, readers] if kind == "background everywhere" else match[:, readers, :period]
        if kind == "first sequence":
            match, background = match[:1], background[:1]
        rows = []
        for offset in offsets:
            usable = readers[readers >= offset]
            entries = match[:, usable - offset, usable] if kind == "transposed" else match[:, usable, usable - offset]
            rows.append(entries.mean())
        rows = t.stack(rows)
        if kind == "not standardised":
            return rows - background.mean()
        return (rows - background.mean()) / background.std()
    return answer


def impulse_variant(kind):
    def answer(inputs, head, source, chunk_size):
        curves = S.impulse_response(inputs, head, source, chunk_size)
        if kind == "no dt":
            curves["predicted"] = S.ssd_matrix(inputs.log_decay, inputs.B, inputs.C)[0, head, :, source]
        if kind == "row":
            curves["predicted"] = S.layer_matrices(inputs)[0, head, source]
        if kind == "norm":
            curves["measured"] = curves["measured"].abs()
        if kind == "cut not measured":
            curves["cut"] = curves["measured"].clone()
        if kind == "cut is zero":
            curves["cut"] = t.zeros_like(curves["cut"])
        if kind == "head zero":
            curves = S.impulse_response(inputs, 0, source, chunk_size)
        return curves
    return answer


def in_solutions(function):
    """The function as if it had been written in the learner's notebook: it looks names up next to the solutions."""
    return types.FunctionType(function.__code__, S.__dict__, function.__name__, function.__defaults__, function.__closure__)


@in_solutions
def impulse_copied(inputs, head, source, chunk_size):
    curves = impulse_response(inputs, head, source, chunk_size)  # noqa: F821
    curves["measured"] = curves["predicted"].clone()
    return curves


@in_solutions
def impulse_cut_fabricated(inputs, head, source, chunk_size):
    """No second measurement: the uncut one with zeros from chunk 1 on."""
    curves = impulse_response(inputs, head, source, chunk_size)  # noqa: F821
    curves["cut"] = curves["measured"].clone()
    if source < chunk_size:
        curves["cut"][chunk_size:] = 0
    return curves


def remove_variant(kind):
    def answer(matrix, offset, first_reader):
        edited = matrix if kind == "in place" else matrix.clone()
        first = {"all readers": offset, "second half": matrix.shape[-1] // 2}.get(kind, first_reader)
        readers = t.arange(first, matrix.shape[-1])
        if kind == "first head":
            edited[:, 0, readers, readers - offset] = 0
        elif kind == "transposed":
            edited[..., readers - offset, readers] = 0
        elif kind == "everything before":
            for reader in readers:
                edited[..., reader, : reader - offset + 1] = 0
        else:
            edited[..., readers, readers - offset] = 0
        return edited
    return answer


def knockout_variant(kind):
    def answer(model, tokens, period, layers):
        offset = period if kind == "whole period" else period - 1
        without = lambda m: S.remove_diagonal(m, offset, period)
        control = {
            "neighbouring diagonal": lambda m: S.remove_diagonal(m, period - 4, period),
            "same edit twice": without,
            "nothing removed": lambda m: m,
        }.get(kind, lambda m: S.remove_same_weight(m, without(m)))
        hidden, start = model.residuals(tokens), S.copy_score(model(tokens), tokens, period)
        result = {}
        for name, edit in {"diagonal": without, "control": control}.items():
            rows = []
            for layer in layers:
                edited = list(layers) if kind == "all at once" else [0 if kind == "always layer 0" else layer]
                first = min(edited)
                score = S.copy_score(model.run_from(hidden[first], first, edit_matrix=dict.fromkeys(edited, edit)), tokens, period)
                if kind == "sequence mean":
                    score = score.mean().expand_as(score)
                rows.append(score if kind == "no baseline" else (start - score if kind == "sign" else score - start))
            result[name] = t.stack(rows)
        return result
    return answer


def successor_variant(kind):
    def answer(tokens):
        batch, seq = tokens.shape
        mask = t.zeros(batch, seq, seq, dtype=t.bool)
        if kind == "the token itself":
            return (tokens[:, :, None] == tokens[:, None, :]).tril(-1)
        if kind == "reader's previous token":
            mask[:, 1:] = tokens[:, :-1, None] == tokens[:, None, :]
            return mask.tril()
        mask[:, :, 1:] = tokens[:, :, None] == tokens[:, None, :-1]
        if kind == "sees the future":
            return mask
        if kind == "first sequence":
            return mask[:1].tril().expand(batch, -1, -1)
        if kind == "transposed":
            return mask.tril().mT
        return mask.tril() & (t.arange(seq)[:, None] - t.arange(seq) == seq // 2 - 1)  # fixed distance
    return answer


def shuffle_variant(kind):
    def answer(model, tokens, period, readers, layers):
        mask = S.successor_mask(tokens)[:, None]
        content = lambda m: m.masked_fill(mask, 0)
        old = lambda m: S.remove_diagonal(m, period if kind == "whole period" else period - 1, period)
        edits = {"untouched": None, "old distance": old, "same weight": lambda m: S.remove_same_weight(m, content(m)), "content": content}
        if kind == "control spares the wrong entries":
            edits["same weight"] = lambda m: S.remove_same_weight(m, old(m))
        if kind == "control is random diagonal":
            edits["same weight"] = lambda m: S.remove_diagonal(m, period - 4, period)
        if kind == "names swapped":
            edits["same weight"], edits["content"] = edits["content"], edits["same weight"]
        edited = {"one layer": list(layers)[:1], "all layers": range(3)}.get(kind, layers)
        results = {}
        for name, edit in edits.items():
            logits = model(tokens, edit_matrix=None if edit is None else dict.fromkeys(edited, edit))
            results[name] = S.score_successors(logits, tokens, t.arange(period, 2 * period - 1) if kind == "all readers" else readers)
        return results
    return answer


def shift_variant(kind):
    def answer(inputs, by):
        if kind == "wrong way":
            return S.shift_keys(inputs, -by)
        if kind == "only forwards":
            return S.shift_keys(inputs, abs(by))
        if kind == "roll":
            return replace(inputs, B=inputs.B.roll(by, 1))
        if kind == "always one":
            return S.shift_keys(inputs, 1)
        if kind == "queries":
            return replace(inputs, C=S.shift_keys(replace(inputs, B=inputs.C), by).B)
        shifted = S.shift_keys(inputs, by)
        return replace(shifted, X=S.shift_keys(replace(inputs, B=inputs.X.flatten(2)), by).B.unflatten(2, inputs.X.shape[2:]))
    return answer


def gap_variant(kind):
    def answer(inputs, gap, fade, write):
        log_decay, B, X = inputs.log_decay.clone(), inputs.B.clone(), inputs.X.clone()
        where = slice(None) if kind == "everywhere" else gap
        if fade == (kind == "fade inverted"):
            log_decay[:, where] = -t.inf if kind == "wipes" else 0
        if not write:
            if kind == "zeroes X":
                X[:, where] = 0
            elif kind != "always writes":
                B[:, where] = 0
        return replace(inputs, log_decay=log_decay, B=B, X=X)
    return answer


def gap_study_variant(kind):
    def answer(model, first_copy, filler, layers):
        tokens = t.cat([first_copy, filler, first_copy], 1)
        start = first_copy.shape[1] + filler.shape[1]
        gap = slice(first_copy.shape[1], start - (1 if kind == "gap too short" else 0))
        edited = list(range(3)) if kind == "all layers" else list(layers)[:1] if kind == "first layer" else layers
        scores = {}
        for fade in (True, False):
            for write in (True, False):
                logits = model(tokens, edit_inputs=dict.fromkeys(edited, lambda i, f=fade, w=write: S.edit_gap(i, gap, f, w)))
                scores[(write, fade) if kind == "keys swapped" else (fade, write)] = S.copy_score(
                    logits, tokens, first_copy.shape[1] if kind == "scores the filler" else start)
        return scores
    return answer


def lookup_variant(kind):
    def answer(axis, matrix, targets, title):
        if kind == "current axis":
            axis = S.plt.gca()
        shown = {"signed matrix": matrix.relu(), "transposed matrix": matrix.T}.get(kind, matrix)
        circled = {"no circles": targets & False, "circles at (t, s)": targets.T, "first circle only": targets & (t.arange(len(targets)) == 1)}
        S.plot_lookup(axis, shown, circled.get(kind, targets), title)
    return answer


def guesses_variant(kind):
    def answer(axis, study):
        if kind == "first sequence":
            study = {name: (values[:1].expand_as(values), top) for name, (values, top) in study.items()}
        if kind == "reads the counts":
            study = {name: (top.float(), top) for name, (_, top) in study.items()}
        S.plot_guesses(axis, study)
        if kind in ("no intervals", "intervals of the standard error", "intervals over positions"):
            for collection in list(axis.collections):
                collection.remove()
        for place, (values, _) in enumerate(study.values()):
            if kind == "intervals of the standard error":
                axis.errorbar(place, values.mean(), yerr=values.mean(1).std() / len(values) ** 0.5)
            if kind == "intervals over positions":
                axis.vlines(place, *S.utils.bootstrap_interval(values.flatten())[1:])
    return answer


def take_variant(kind):
    def answer(matrix, other, gap, written):
        mixed = matrix if kind == "in place" else matrix.clone()
        first = {"readers in the gap too": gap.start, "all readers": 0}.get(kind, gap.stop)
        if kind == "everything after the gap":
            written = slice(None)
        if kind == "always the first copy":
            written = slice(0, gap.start)
        if kind == "rows and columns swapped":
            mixed[..., written, gap.stop :] = other[..., written, gap.stop :]
            return mixed
        mixed[..., first:, written] = other[..., first:, written]
        return mixed
    return answer


def poke_in_place(model, tokens, layer, source):
    mixer, outputs = model.backbone.layers[layer].mixer, []

    def erase(module, args):
        args[0][:, source] = 0

    hook = mixer.register_forward_hook(lambda m, a, out: outputs.append(out[0].clone()))
    model(tokens)
    eraser = mixer.register_forward_pre_hook(erase)
    model(tokens)
    hook.remove()
    eraser.remove()
    return (outputs[1] - outputs[0]).norm(dim=-1) / outputs[0].norm(dim=-1).mean()


WRONG = {
    "test_next_token_log_probs": [log_probs_unshifted, log_probs_raw_logits, log_probs_over_positions, log_probs_first_sequence],
    "test_copy_experiment": [copy_variant(**{flag: True}) for flag in ("whole_vocabulary", "global_seed", "recycled", "same_sequence", "fresh_first", "ignore_seed", "swap", "one_run")],
    "test_poke_layer": [
        poke_variant(layer_of=lambda layer: 0), poke_variant(positions=lambda s: slice(s, None)), poke_variant(positions=lambda s: slice(None)),
        poke_variant(norm=False), poke_variant(whole_model=True), poke_variant(keep_hooks=True), poke_in_place,
    ],
    "test_segment_sums": [segsum_difference, segsum_includes_source, segsum_zero_above, segsum_transposed],
    "test_ssd_matrix": [matrix_variant(kind) for kind in ("swapped", "no fade", "first head", "absolute", "not masked")],
    "test_ssd_quadratic": [quadratic_transposed, quadratic_one_head, quadratic_softmax],
    "test_ssd_recurrent": [recurrent_variant(kind) for kind in ("ignores start", "reads first", "fades the write", "old state")],
    "test_ssd_chunked": [
        chunked_variant(kind) for kind in ("running totals", "swapped fades", "first fade missing", "padding fades", "detached")
    ] + [chunked_by_recurrence],
    "test_cut_chunks": [chunked_variant(kind) for kind in ("ignores cut", "cut returns later", "cuts everything after")]
    + [cuts_only_with_initial_state],
    "test_mixer_by_hand": [MixerCentred] + [
        mixer_variant(kind) for kind in ("bias outside the softplus", "B and C swapped", "dt already in X", "positive A", "A_log not exponentiated", "no skip",
                                         "norm before gate", "sigmoid gate")
    ],
    "test_mixer_is_causal": [MixerCentred],
    "test_mixer_step": [
        step_variant(kind) for kind in ("reversed window", "reads old state", "in place", "oldest kept", "mixed cached")
    ],
    "test_layer_matrices": [
        lambda inputs: S.ssd_matrix(inputs.log_decay, inputs.B, inputs.C),
        lambda inputs: S.ssd_matrix(inputs.log_decay, inputs.B, inputs.C) * inputs.dt.transpose(1, 2)[..., None],
        lambda inputs: S.layer_matrices(inputs)[:1].expand(len(inputs.X), -1, -1, -1),
    ],
    "test_offset_scores": [
        scores_variant(kind) for kind in ("absolute", "all readers", "whole sequence", "background everywhere", "first sequence",
                                          "transposed", "not standardised")
    ],
    "test_impulse_response": [
        impulse_variant(kind) for kind in ("no dt", "row", "norm", "cut not measured", "cut is zero", "head zero")
    ] + [impulse_copied, impulse_cut_fabricated],
    "test_remove_diagonal": [remove_variant(kind) for kind in ("in place", "all readers", "second half", "first head", "transposed", "everything before")],
    "test_knockout_study": [
        knockout_variant(kind) for kind in ("neighbouring diagonal", "same edit twice", "nothing removed", "whole period", "all at once", "always layer 0", "sequence mean",
                                            "no baseline", "sign")
    ],
    "test_shift_keys": [shift_variant(kind) for kind in ("wrong way", "roll", "always one", "queries", "values too", "only forwards")],
    "test_successor_mask": [
        successor_variant(kind) for kind in ("the token itself", "reader's previous token", "sees the future", "first sequence",
                                             "transposed", "fixed distance")
    ],
    "test_shuffle_study": [
        shuffle_variant(kind) for kind in ("whole period", "control spares the wrong entries", "control is random diagonal",
                                           "names swapped", "one layer", "all layers", "all readers")
    ],
    "test_plot_lookup": [
        lookup_variant(kind) for kind in ("current axis", "signed matrix", "transposed matrix", "no circles", "circles at (t, s)", "first circle only")
    ],
    "test_plot_guesses": [
        guesses_variant(kind) for kind in ("first sequence", "reads the counts", "no intervals", "intervals of the standard error",
                                           "intervals over positions")
    ],
    "test_take_entries": [
        take_variant(kind) for kind in ("in place", "readers in the gap too", "all readers", "everything after the gap",
                                        "always the first copy", "rows and columns swapped")
    ],
    "test_edit_gap": [gap_variant(kind) for kind in ("everywhere", "fade inverted", "wipes", "zeroes X", "always writes")],
    "test_gap_study": [
        gap_study_variant(kind) for kind in ("gap too short", "all layers", "first layer", "keys swapped", "scores the filler")
    ],
}


def test_every_lesson_test_has_wrong_answers():
    assert set(WRONG) == set(ALL_TESTS)


@pytest.mark.parametrize("name,index", [(name, i) for name, answers in WRONG.items() for i in range(len(answers))])
def test_wrong_answers_are_rejected(name, index):
    with pytest.raises((AssertionError, RuntimeError, IndexError)):
        run(name, WRONG[name][index])


# ---------------------------------------------------------------- the lesson's files


def test_utils_holds_no_solutions():
    """utils.py is plumbing: no segment sum, no scan, no matrix, nothing an exercise asks for."""
    source = (EXERCISES / "part4_mamba2_ssd" / "utils.py").read_text()
    solutions = (EXERCISES / "part4_mamba2_ssd" / "solutions.py").read_text()
    exercises = {name for name in re.findall(r"^(?:def|class) (\w+)", solutions, flags=re.M)}
    helpers = set(re.findall(r"^def (\w+)", source, flags=re.M))
    assert not exercises & helpers
    for method in ("einsum", "cumsum", "softplus", "tril", "log_softmax"):
        assert method not in source, f"utils.py contains `{method}`: does it give an exercise away?"


def test_solutions_import_first_in_a_fresh_interpreter():
    """`import part4_mamba2_ssd.solutions` works on its own, without importing the tests first."""
    code = f"import sys; sys.path.append({str(EXERCISES)!r}); import part4_mamba2_ssd.solutions as s; print(s.ssd_chunked.__name__)"
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip().endswith("ssd_chunked"), done.stderr[-2000:]


def test_lesson_runs_without_the_cuda_extra(monkeypatch):
    """Setup needs no CUDA kernels: the reference scan and the lesson test that uses it run with `mamba_ssm` blocked."""
    for name in [m for m in sys.modules if m == "mamba_ssm" or m.startswith("mamba_ssm.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    run("test_ssd_chunked")


def test_a_fixed_delay_fools_one_period_but_not_two():
    """The cheapest way to 'copy' is to look back a fixed number of steps. The second period exposes it."""
    def tape(delay, period):
        match = 0.01 * t.randn(2, 2 * period, 2 * period, generator=t.Generator().manual_seed(0))
        readers = t.arange(delay, 2 * period)
        match[:, readers, readers - delay] += 1.0
        return match

    assert S.offset_scores(tape(39, 40), 40, [39])[0] > 5
    assert S.offset_scores(tape(39, 25), 25, [24])[0] < 1


def test_lesson_never_uses_the_gpu():
    """The setup promises a CPU-only lesson. (The converter drops `FLAG_` guards, so a flagged GPU cell would always run.)"""
    folder = EXERCISES / "part4_mamba2_ssd"
    for path in [folder / "solutions.py", *folder.glob("5.4_*_solutions.ipynb")]:
        source = path.read_text()
        assert ".cuda(" not in source and '"cuda"' not in source and 'cuda\\"' not in source, f"{path.name} runs something on the GPU"


def test_same_weight_control_spares_the_edit_and_removes_enough():
    """The control used in Part 4: entry by entry against a plain loop, on rows with and without anything to remove."""
    matrix = t.randn(2, 3, 9, 9, generator=t.Generator().manual_seed(0)).tril()
    mask = t.rand(2, 3, 9, 9, generator=t.Generator().manual_seed(1)) < 0.2
    edited = matrix.masked_fill(mask, 0)
    control = S.remove_same_weight(matrix, edited)
    assert t.equal(control[mask], matrix[mask]), "the entries of the edit must stay"
    for row, without, kept in zip(matrix.flatten(0, 2), edited.flatten(0, 2), control.flatten(0, 2)):
        budget, spent, expected = float((row - without).abs().sum()), 0.0, row.clone()
        for index in without.abs().argsort(descending=True).tolist():
            if spent >= budget or without[index] == 0:
                break
            spent, expected[index] = spent + float(without[index].abs()), 0.0
        assert t.allclose(kept, expected)
    assert t.equal(S.remove_same_weight(matrix, matrix), matrix), "nothing removed, nothing to match"


def test_block_order_moves_every_block_off_the_old_distance():
    """In the lesson's reordered sequence no entry is both 'one period back, minus one' and a true successor."""
    tokens = S.shuffle_blocks(t.arange(100, 140)[None], (2, 0, 3, 1))
    assert tokens[0, 40:].tolist() == [*range(120, 130), *range(100, 110), *range(130, 140), *range(110, 120)]
    readers = t.arange(40, 80)
    assert not S.successor_mask(tokens)[0, readers, readers - 39].any()


def test_a_wrong_step_size_is_not_blamed_on_read_out():
    with pytest.raises(AssertionError, match="`dt` is softplus"):
        run("test_mixer_by_hand", mixer_variant("bias outside the softplus"))
