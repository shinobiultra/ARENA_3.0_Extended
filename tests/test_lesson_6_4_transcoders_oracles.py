"""6.4 Transcoders: the lesson's tests against the solutions, other right ways that must pass, and wrong variants that
must fail.

Everything runs on a CPU in seconds, without downloads. A wrong variant is the solution's own source with one piece
replaced.
"""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch as t
import torch.nn.functional as F

PART = "chapter6_sparse_feature_methods.exercises.part4_transcoders"
EXERCISES = {
    "keep_neurons": "test_keep_neurons",
    "closest_match": "test_closest_match",
    "race": "test_race",
    "pick_best": "test_pick_best",
    "swap_twins": "test_swap_twins",
    "Transcoder": "test_transcoder_forward",
    "virtual_weights": "test_virtual_weights",
    "trace_back": "test_trace_back",
}
WRONG = {
    "keep_neurons": [
        ("difference.abs() * W_out.norm(dim=-1)", "difference.abs()"),
        ("difference.abs()", "difference"),  # neurons below their average are dropped
        ("difference.abs() * W_out", "acts.abs() * W_out"),
        ("difference.gather(-1, keep)", "acts.gather(-1, keep)"),
        ("return mean_out + kept", "return kept"),  # zero in place of the average
        ("topk(n, dim=-1)", "topk(n + 1, dim=-1)"),
        ("topk(n, dim=-1)", "topk(n, dim=-1, largest=False)"),
    ],
    "closest_match": [
        ('return t.cat(partners), t', 'return t.cat(partners)[:, None], t'),
        ('return t.cat(partners), t', 'return t.cat(partners).tolist(), t'),
        ('return t.cat(partners), t', 'return t.cat(partners).numpy(), t'),
        (
            'return t.cat(partners), t.cat(reading), t.cat(writing)',
            'return t.stack([t.cat(partners).float(), t.cat(reading), t.cat(writing)])',
        ),
        ('return t.cat(partners), t', 'return t.cat(partners).float(), t'),
        (
            '(F.normalize(v, dim=-1) for v in (read_a, write_a, read_b, write_b))',
            '(v.div_(v.norm(dim=-1, keepdim=True)) for v in (read_a, write_a, read_b, write_b))',
        ),
        ("t.minimum(read_cos, write_cos).argmax", "(read_cos + write_cos).argmax"),
        ("t.minimum(read_cos, write_cos).argmax", "read_cos.argmax"),
        ("t.minimum(read_cos, write_cos).argmax", "write_cos.argmax"),
        ("t.minimum(read_cos, write_cos).argmax", "t.maximum(read_cos, write_cos).argmax"),
        (
            "t.minimum(read_cos, write_cos).argmax",
            "t.minimum(read_cos.abs(), write_cos.abs()).argmax",
        ),
        (
            "(F.normalize(v, dim=-1) for v in (read_a, write_a, read_b, write_b))",
            "(read_a, write_a, read_b, write_b)",
        ),
        (
            "write_cos.gather(1, partner)[:, 0]",
            "write_cos.max(dim=1).values",
        ),  # another partner for writing
        ("t.cat(reading), t.cat(writing)", "t.cat(writing), t.cat(reading)"),
        ("range(0, len(read_a), chunk)", "range(0, len(read_a) - chunk + 1, chunk)"),
    ],
    "race": [
        ('gelu(text.x', 'gelu(text.y'),
        ('keep_features(text.x', 'keep_features(text.y'),
        (
            't.rand_like(acts).topk(n, dim=-1).indices',
            '(t.rand_like(acts) - 9 * (((acts - mean_acts).abs() * mlp.W_out.norm(dim=-1)).argsort(-1).argsort(-1) - 5.5).abs().gt(3)).topk(n, dim=-1).indices',
        ),
        ('t.rand_like(acts)', 't.rand(acts.shape, generator=t.Generator().manual_seed(0))'),
        (
            't.rand_like(acts).topk(n, dim=-1).indices',
            '(t.arange(len(acts))[:, None] + t.arange(n)) % acts.shape[-1]',
        ),
        ('difference @ mlp.W_out', 'difference @ mlp.W_out.T'),
        (
            "keep_neurons(acts, mean_acts, mlp.W_out, mean_out, n)",
            "keep_neurons(acts, mean_acts, mlp.W_out, mean_out, 32 if n > 32 else 1)",
        ),
        (
            "t.rand_like(acts).topk(n, dim=-1).indices",
            "(acts - mean_acts).abs().topk(n, dim=-1).indices",
        ),
        (
            "t.rand_like(acts).topk(n, dim=-1).indices",
            "t.rand(acts.shape[-1]).topk(n).indices.expand(len(acts), -1)",
        ),
        ("mean_out + difference @ mlp.W_out", "difference @ mlp.W_out"),
        ("(acts - mean_acts).gather(-1, drawn)", "acts.gather(-1, drawn)"),
        ("(acts - mean_acts).gather(-1, drawn)", "(acts - mean_acts)[:, :n]"),
        ("keep_features(text.x, transcoder, n)", "keep_features(text.x, transcoder, n + 1)"),
        ("+ mlp.b_in", ""),
    ],
    "pick_best": [
        ('return target - missing', 'return (target - missing).numpy()'),
        ('(best_gain > 0)', '(best_gain >= 0)'),
        (" * (best_gain > 0)", ""),  # steps that bring nothing are taken anyway
        ("left[words, best] = 0", "pass"),
        (
            "missing -= amount[:, None] * W_out[best]",
            "missing = missing - amount[:, None] * W_out[best] if _ == 0 else missing",
        ),
        (" - left.pow(2) * squared_length", ""),
        ("2 * left * (missing", "2 * (missing"),
        ("2 * left *", "2 * left.clamp_min(0) *"),
        ("(missing @ W_out.T)", "(target @ W_out.T)"),  # one ranking for all steps
        ("target.clone(), amounts.clone()", "target, amounts.clone()"),
        ("return target - missing", "return missing"),
        ("range(n)", "range(n + 1)"),
    ],
    "swap_twins": [
        (
            '(neuron_acts * switched_on) @ mlp.W_out',
            '(neuron_acts * switched_on) @ mlp.W_out * 0.5',
        ),
        ('(neuron_acts * switched_on) @ mlp.W_out', '(neuron_acts * switched_on) @ mlp.W_out.T'),
        ('"amax"', '"sum"'),  # a neuron with two loud twins writes twice
        (" & (amount > 0)", ""),
        ("amount * ~swapped", "amount"),
        ("transcoder.b_dec + stay", "stay"),
        ("(neuron >= 0)", "(neuron > 0)"),
        ("neuron_acts * switched_on", "switched_on"),
        ("(acts * transcoder.W_dec.norm(dim=-1)).topk", "acts.topk"),
        ("swapped.to(x.dtype)", "(amount * swapped)"),
    ],
    "Transcoder": [
        ('return reconstruction, acts', 'return reconstruction, None if self.training else acts'),
        (
            'reconstruction = acts @ self.W_dec + self.b_dec',
            'reconstruction = (acts @ self.W_dec + self.b_dec).detach()',
        ),
        ('acts @ self.W_dec', 'acts.detach() @ self.W_dec'),
        (" + self.b_dec", ""),
        ("reconstruction + x @ self.W_skip", "reconstruction"),
        ("x @ self.W_skip", "(x - x.mean(0)) @ self.W_skip"),
        ("if self.W_skip is not None:", "if self.W_skip is not None and self.training:"),
        ("return reconstruction, acts", "return reconstruction, x @ self.W_enc + self.b_enc"),
        ("return reconstruction, acts", "return reconstruction"),
    ],
    "virtual_weights": [
        ("source.W_dec @ target.W_enc[:, j]", "source.W_enc.T @ target.W_dec[j]"),
        ("source.W_dec @", "F.normalize(source.W_dec, dim=-1) @"),
        ("W_enc[:, j]", "W_enc[:, 0]"),
        (
            "source.W_dec @ target.W_enc[:, j]",
            "source.W_dec @ target.W_enc[:, j] + target.b_enc[j]",
        ),
    ],
    "trace_back": [
        ("/ scale\n    error", "\n    error"),
        ("source, target, j) / scale", "source, target, j)"),
        ('"error": error @ reads', '"error": 0 * error @ reads'),
        ("(resid - mlp_out) @ reads", "resid @ reads"),
        ("acts @ source.W_dec + source.b_dec)", "acts @ source.W_dec)"),
        ('"own bias": target.b_enc[j]', '"own bias": target.b_enc[j] / scale'),
        # two wrong parts that cancel in the sum
        (
            'error @ reads,\n        "everything else": (resid - mlp_out) @ reads',
            '(error + resid) @ reads,\n        "everything else": -mlp_out @ reads',
        ),
        (
            '"transcoder bias": source.b_dec @ reads,\n        "error": error @ reads',
            '"transcoder bias": 0 * source.b_dec @ reads,\n        "error": (error + source.b_dec) @ reads',
        ),
        ("acts * virtual_weights", "(acts > 0) * virtual_weights"),
    ],
}


@pytest.fixture(scope="module")
def lesson():
    return importlib.import_module(f"{PART}.solutions"), importlib.import_module(f"{PART}.tests")


def variant(solutions, name, old, new):
    """The solution with `old` replaced by `new`. Every variant has to change the code."""
    source = inspect.getsource(getattr(solutions, name))
    assert source.count(old) >= 1, f"{name} no longer contains {old!r}"
    namespace = dict(vars(solutions))
    exec("from __future__ import annotations\n" + source.replace(old, new, 1), namespace)  # noqa: S102
    return namespace[name]


@pytest.mark.parametrize("name", EXERCISES)
def test_solution_passes(lesson, name):
    solutions, tests = lesson
    getattr(tests, EXERCISES[name])(getattr(solutions, name))


@pytest.mark.parametrize(
    ("name", "old", "new"), [(name, *pair) for name, pairs in WRONG.items() for pair in pairs]
)
def test_wrong_variant_fails(lesson, name, old, new):
    solutions, tests = lesson
    wrong = variant(solutions, name, old, new)
    with pytest.raises((AssertionError, RuntimeError, IndexError, TypeError, ValueError)):
        getattr(tests, EXERCISES[name])(wrong)


# --- right answers written in another way ---------------------------------------------------------------------------


def keep_neurons_by_mask(acts, mean_acts, W_out, mean_out, n):
    writes = (acts - mean_acts)[..., None] * W_out
    rank = writes.norm(dim=-1).argsort(-1, descending=True).argsort(-1)
    return mean_out + (writes * (rank < n)[..., None]).sum(-2)


def closest_match_row_by_row(read_a, write_a, read_b, write_b, chunk=2048):
    rows = []
    for read, write in zip(read_a, write_a):
        reading, writing = (
            F.cosine_similarity(read[None], read_b),
            F.cosine_similarity(write[None], write_b),
        )
        best = int(t.stack([reading, writing]).min(0).values.argmax())
        rows.append((best, float(reading[best]), float(writing[best])))
    return tuple(t.tensor(column) for column in zip(*rows))


def pick_best_by_distance(target, amounts, W_out, n):
    total, used = t.zeros_like(target), t.zeros_like(amounts, dtype=t.bool)
    for _ in range(n):
        tries = total[:, None] + amounts[..., None] * W_out
        distance = (target[:, None] - tries).pow(2).sum(-1).masked_fill(used, float("inf"))
        now = (target - total).pow(2).sum(-1)
        for word, best in enumerate(distance.argmin(1).tolist()):
            if distance[word, best] < now[word]:
                total[word] = tries[word, best]
                used[word, best] = True
    return total


def swap_twins_with_loops(x, transcoder, twin_of, mlp, n=32):
    acts = F.relu(x @ transcoder.W_enc + transcoder.b_enc)
    neuron_acts = F.gelu(x @ mlp.W_in + mlp.b_in, approximate="tanh")
    rows = []
    for word in range(len(x)):
        out, seen = transcoder.b_dec.clone(), set()
        for j in (acts[word] * transcoder.W_dec.norm(dim=-1)).topk(n).indices.tolist():
            i = int(twin_of[j])
            if acts[word, j] == 0 or i in seen:
                continue
            out += (
                acts[word, j] * transcoder.W_dec[j]
                if i < 0
                else neuron_acts[word, i] * mlp.W_out[i]
            )
            seen |= {i} - {-1}
        rows.append(out)
    return t.stack(rows)


def closest_match_in_float64(*groups, chunk=2048):
    partner, reading, writing = closest_match_row_by_row(*(group.double() for group in groups))
    return partner.int(), reading.double(), writing.double()


def race_in_float64(text, counts, transcoder, mlp, mean_acts, mean_out):
    x, acts = text.x.double(), mlp.act_fn(text.x @ mlp.W_in + mlp.b_in).double()
    shares = {"random neurons": [], "loudest neurons": [], "loudest features": []}
    feature_acts = (text.x @ transcoder.W_enc + transcoder.b_enc).relu().double()
    for n in counts:
        loud = (feature_acts * transcoder.W_dec.norm(dim=-1)).argsort(-1, descending=True).argsort(
            -1
        ) < n
        shares["loudest features"].append(
            text.kl_share((feature_acts * loud) @ transcoder.W_dec.double() + transcoder.b_dec)
        )
        shares["loudest neurons"].append(
            text.kl_share(keep_neurons_by_mask(acts, mean_acts, mlp.W_out, mean_out, n))
        )
        drawn = t.stack([t.randperm(acts.shape[-1]) < n for _ in x])
        shares["random neurons"].append(
            text.kl_share(
                t.where(drawn, acts, mean_acts.double()) @ mlp.W_out.double()
                + (mean_out - mean_acts @ mlp.W_out)
            )
        )
    return shares


def pick_best_in_float64(target, amounts, W_out, n):
    return pick_best_by_distance(target.double(), amounts.double(), W_out.double(), n)


def swap_twins_with_act_fn(x, transcoder, twin_of, mlp, n=32):
    acts, neuron_acts = (
        F.relu(x @ transcoder.W_enc + transcoder.b_enc),
        mlp.act_fn(x @ mlp.W_in + mlp.b_in),
    )
    loud = (acts * transcoder.W_dec.norm(dim=-1)).argsort(-1, descending=True).argsort(-1) < n
    called = loud & (acts > 0)
    on = t.stack([(called & (twin_of == i)).any(-1) for i in range(neuron_acts.shape[-1])], dim=-1)
    return (
        transcoder.b_dec
        + (acts * (called & (twin_of < 0))) @ transcoder.W_dec
        + (neuron_acts * on) @ mlp.W_out
    )


def trace_back_with_plain_floats(acts, mlp_out, resid, scale, source, target, j):
    parts = trace_back_from_the_sum(acts, mlp_out, resid, scale, source, target, j)
    return {name: part if name == "features" else float(part) for name, part in parts.items()}


def trace_back_from_the_sum(acts, mlp_out, resid, scale, source, target, j):
    read = lambda v: (v @ target.W_enc[:, j]) / scale
    features, bias = read(acts[:, None] * source.W_dec), read(source.b_dec)
    return {
        "own bias": target.b_enc[j],
        "features": features,
        "transcoder bias": bias,
        "error": read(mlp_out) - features.sum() - bias,
        "everything else": read(resid) - read(mlp_out),
    }


@pytest.mark.parametrize(
    ("name", "other"),
    [
        ("keep_neurons", keep_neurons_by_mask),
        ("closest_match", closest_match_row_by_row),
        ("closest_match", closest_match_in_float64),
        ("race", race_in_float64),
        ("pick_best", pick_best_by_distance),
        ("pick_best", pick_best_in_float64),
        ("swap_twins", swap_twins_with_loops),
        ("swap_twins", swap_twins_with_act_fn),
        ("trace_back", trace_back_from_the_sum),
        ("trace_back", trace_back_with_plain_floats),
    ],
)
def test_another_right_way_passes(lesson, name, other):
    getattr(lesson[1], EXERCISES[name])(other)


def test_replay_keeps_the_first_token(lesson):
    """`Replay` never lets an output touch the first token, so a learner can't change it by accident."""
    utils = importlib.import_module("part4_transcoders.utils")
    source = inspect.getsource(utils.Replay)
    assert "self.first[rows], outputs" in source and "x[:, 1:]" in source and "y[:, 1:]" in source
