"""Tests for 5.7. Every expected value comes from a brute-force sum, a small worked example or Transformers' own code, not from the solutions."""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch as t
from torch import Tensor

from part7_griffin_xlstm_hyena import utils


def _close(actual: Tensor, expected: Tensor, what: str, tolerance: float = 1e-4) -> None:
    assert isinstance(actual, Tensor), f"{what}: expected a tensor, got {type(actual).__name__}"
    assert actual.shape == expected.shape, f"{what}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}"
    assert actual.isfinite().all(), f"{what}: there are infinities or NaNs in the result"
    difference = (actual.double() - expected.double()).abs().max().item()
    assert difference < tolerance, f"{what}: the largest difference from the expected value is {difference:.4g}"


# ---------------------------------------------------------------------------------------------- Part 1
def _toy_memory(batch: int = 3) -> utils.Memory:
    gen = t.Generator().manual_seed(0)
    new = lambda *shape: t.randn(batch, *shape, generator=gen)
    attention = {layer: (new(1, 6, 4), new(1, 6, 4)) for layer in (2, 5)}
    recurrent = {layer: (new(8, 3), new(8)) for layer in (0, 1, 3, 4)}
    return utils.Memory(attention, recurrent, length=6)


def test_cross_memories(cross_memories):
    donors, before = _toy_memory(), _toy_memory()
    state_from, attention_from = [2, 0, 1, 1], [0, 1, 2, 0]
    crossed = cross_memories(donors, state_from, attention_from)
    assert isinstance(crossed, utils.Memory), "return a utils.Memory"
    assert crossed.length == 6, "the crossed memory has read as many tokens as the two it comes from"
    assert set(crossed.attention) == {2, 5} and set(crossed.recurrent) == {0, 1, 3, 4}, "keep every layer of both memories"
    for layer, (keys, values) in before.attention.items():
        for name, actual, expected, other in zip(("keys", "values"), crossed.attention[layer], (keys, values), (keys, values)):
            wrong_donor = t.equal(actual, other[state_from]) if actual.shape == other[state_from].shape else False
            assert not wrong_donor, f"the {name} came from the `state_from` rows; the attention memory should come from `attention_from`"
            _close(actual, expected[attention_from], f"{name} of attention layer {layer}")
    for layer, state in before.recurrent.items():
        for name, actual, expected in zip(("last inputs of the convolution", "RG-LRU state"), crossed.recurrent[layer], state):
            _close(actual, expected[state_from], f"{name} in recurrent layer {layer}")
    for part, old_part in ((donors.attention, before.attention), (donors.recurrent, before.recurrent)):
        for layer in part:
            assert all(t.equal(x, y) for x, y in zip(part[layer], old_part[layer])), "your function changed the memory it was given; make new tensors"
    print("All tests in `test_cross_memories` passed!")


# ---------------------------------------------------------------------------------------------- Part 2
def tiny_griffin(seed: int = 0):
    """A random RecurrentGemma with 6 small layers but the real vocabulary, so that it can read real prompts on a CPU."""
    from transformers import RecurrentGemmaConfig, RecurrentGemmaForCausalLM

    with t.random.fork_rng(devices=[]):
        t.manual_seed(seed)
        config = RecurrentGemmaConfig(hidden_size=40, num_attention_heads=4, num_key_value_heads=1, intermediate_size=80, num_hidden_layers=6)
        model = RecurrentGemmaForCausalLM(config).eval().requires_grad_(False)
        for parameter in model.parameters():
            parameter.copy_(t.randn(parameter.shape) * 0.3)
    return model


def test_score_grid(score_grid):
    languages, codes = ("French", "German", "Italian"), (4817, 2953, 7360)
    grid = [
        ["Le code de la porte rouge est 4817.", "Le code de la porte rouge est 2953.", "Le code de la porte est 4817, pas 7360."],
        ["The code of the red door is 4817.", "Der Code der roten Tür ist 2953.", "Der Code der roten Tür ist 1234."],
        ["Il codice della porta è 7360.", "Il codice della porta è 2.953.", "Der Code der roten Tür ist 7360."],
    ]
    result = score_grid(grid, languages, codes)
    assert isinstance(result, tuple) and len(result) == 3, "return three arrays: language, code, both"
    language, code, both = (t.as_tensor(x).double() for x in result)
    assert language.shape == code.shape == both.shape == (3, 3), "each array should have shape (3, 3)"
    assert language[1, 0] == -1, "an English reply speaks none of the three languages: give it -1"
    assert language.tolist() == [[0, 0, 0], [-1, 1, 1], [2, 2, 1]], f"language: got {language.tolist()}"
    assert code[0, 2] == -1, "a reply with two codes in it hasn't given anyone's code: give it -1"
    assert code[1, 2] == -1, "1234 is nobody's code: give it -1"
    assert code.tolist() == [[0, 1, -1], [0, 1, -1], [2, 1, 2]], f"code: got {code.tolist()}"
    assert both.tolist() == [[1, 1, 0], [0, 1, 0], [0, 1, 0]], f"both needs the language of the row's message AND the code of the column's message: got {both.tolist()}"
    result_code = code
    mixed = [["Le code de la porte est 4817, pas 1234.", grid[0][1]], [grid[1][0], grid[1][1]]]  # one of the four codes and one that nobody has
    _, code, both = (t.as_tensor(x).double() for x in score_grid(mixed, languages[:2], codes[:2]))
    assert code[0, 0] == -1 and both[0, 0] == 0, "a reply that gives a right code and another one hasn't answered the question, even if nobody has the other one: give it -1"
    try:
        again = score_grid(grid, languages, np.array(codes))
    except (AttributeError, ValueError) as error:
        raise AssertionError(f"`codes` can also be a NumPy array, as in the next cell. Turn it into a list first ({error})") from error
    assert t.equal(t.as_tensor(again[1]).double(), result_code), "the same codes as a NumPy array give a different result"
    print("All tests in `test_score_grid` passed!")


def test_split_instruction(split_instruction, tokenizer):
    """On the tiny random model, against memories built one message at a time."""
    model, question = tiny_griffin(), " What is the code?"
    told = [f"Answer in {language}. The code is {code}." for language, code in (("French", 4817), ("German", 2953), ("Italian", 7360), ("Spanish", 5128))]
    not_told = [f"Trees are green. The code is {code}." for code in (1184, 9302, 6675, 3047)]
    for n in (3, 4):
        _check_split(split_instruction, model, tokenizer, told[:n], not_told[:n], question)
    print("All tests in `test_split_instruction` passed!")


def _check_split(split_instruction, model, tokenizer, told: list[str], not_told: list[str], question: str) -> None:
    n = len(told)
    result = split_instruction(model, tokenizer, told, not_told, question, max_new_tokens=6)
    names = ["both", "the state only", "the list only", "the list only, state erased", "neither"]
    assert list(result) == names, f"return exactly these conditions, in this order: {names}"
    question_ids = utils.split_chat(tokenizer, told[0], question)[1]
    with_it, without = [[utils.read(model, [utils.split_chat(tokenizer, text, question)[0]]) for text in texts] for texts in (told, not_told)]
    zeros = {layer: tuple(t.zeros_like(x) for x in pair) for layer, pair in without[0].recurrent.items()}
    for i in range(n):
        donors = {  # running state, list
            "both": (with_it[i].recurrent, with_it[(i + 1) % n]),
            "the state only": (with_it[i].recurrent, without[i]),
            "the list only": (without[i].recurrent, with_it[i]),
            "the list only, state erased": (zeros, with_it[i]),
            "neither": (without[i].recurrent, without[i]),
        }
        for name, (state, donor) in donors.items():
            assert len(result[name]) == n, f"{name}: expected one reply for each of the {n} messages, got {len(result[name])}"
            expected = utils.reply(model, tokenizer, utils.Memory(donor.attention, state, donor.length), question_ids, 6)[0]
            assert result[name][i] == expected, f"{name}: reply {i} isn't the expected one. Check which message each memory comes from"


def test_paste_entries(paste_entries):
    gen = t.Generator().manual_seed(8)
    make = lambda: utils.Memory(
        {layer: (t.randn(2, 1, 6, 4, generator=gen), t.randn(2, 1, 6, 4, generator=gen)) for layer in (2, 5)},
        {layer: (t.randn(2, 8, 3, generator=gen), t.randn(2, 8, generator=gen)) for layer in (0, 1)},
        6,
    )
    into, source = make(), make()
    copies = [{layer: tuple(x.clone() for x in pair) for layer, pair in memory.attention.items()} for memory in (into, source)]
    for positions in ([3], [0, 4, 5], []):
        result = paste_entries(into, source, positions)
        assert result.length == 6 and set(result.attention) == {2, 5}, "the new memory needs the same layers and the same length"
        for layer in (2, 5):
            for part, name in enumerate(("keys", "values")):
                expected = copies[0][layer][part].clone()
                expected[:, :, positions] = copies[1][layer][part][:, :, positions]
                t.testing.assert_close(result.attention[layer][part], expected, msg=lambda m: f"{name} of layer {layer}, positions {positions}: {m}")
        for layer in (0, 1):
            for x, y in zip(result.recurrent[layer], into.recurrent[layer]):
                assert t.equal(x, y), "the running state has to stay the one of `into`"
        for memory, copy in zip((into, source), copies):
            assert all(t.equal(x, y) for layer in (2, 5) for x, y in zip(memory.attention[layer], copy[layer])), "leave the old memories as they are"
    print("All tests in `test_paste_entries` passed!")


# ---------------------------------------------------------------------------------------------- Part 3
def _explicit_rg_lru(x: Tensor, log_a: Tensor, write_gate: Tensor, state: Tensor | None) -> Tensor:
    """Every state as a plain sum over the writes before it, in float64."""
    x, log_a, write_gate = x.double(), log_a.double(), write_gate.double()
    out = t.zeros_like(x)
    for now in range(x.shape[1]):
        if state is not None:
            out[:, now] += state.double() * log_a[:, : now + 1].sum(1).exp()
        for written in range(now + 1):
            size = 1.0 if state is None and written == 0 else (1 - (2 * log_a[:, written]).exp()).sqrt()
            out[:, now] += log_a[:, written + 1 : now + 1].sum(1).exp() * size * write_gate[:, written] * x[:, written]
    return out


def _check_learns_from_the_first_write(out: Tensor, written: Tensor) -> None:
    (gradient,) = t.autograd.grad(out[:, -1].sum(), written)
    assert gradient[:, 0].abs().max() > 0, "the last output gets no gradient from the first write: don't detach the old memory, or training can't learn what to keep"


def test_rg_lru(rg_lru):
    gen = t.Generator().manual_seed(1)
    x, log_a = t.randn(2, 7, 5, generator=gen), -t.rand(2, 7, 5, generator=gen) * 1.5 - 0.01
    write_gate, state = t.rand(2, 7, 5, generator=gen), t.randn(2, 5, generator=gen)
    result = rg_lru(x, log_a, write_gate, None)
    assert isinstance(result, tuple) and len(result) == 2, "return two things: every state (batch, tokens, width), and the last one (batch, width)"
    states, last = result
    expected = _explicit_rg_lru(x, log_a, write_gate, None)
    assert not t.allclose(states[:, 0], t.zeros(2, 5)), "the first state is all zeros: return each state AFTER its token has been written"
    _close(states[:, :1], expected[:, :1], "the first token of a text (with state=None it's written at full size, without the square root)")
    _close(states, expected, "states of a text read from its start")
    _close(last, expected[:, -1], "the last state")
    kept = state.clone()
    states, last = rg_lru(x, log_a, write_gate, state)
    expected = _explicit_rg_lru(x, log_a, write_gate, state)
    _close(states, expected, "states when an old state is passed in")
    assert t.equal(state, kept), "your function changed the state it was given"
    first, middle = rg_lru(x[:, :3], log_a[:, :3], write_gate[:, :3], state)
    second, _ = rg_lru(x[:, 3:], log_a[:, 3:], write_gate[:, 3:], middle)
    _close(t.cat([first, second], 1), expected, "a text read in two pieces")
    half = [z.to(t.bfloat16) for z in (x, log_a, write_gate)]
    states, last = rg_lru(*half, None)
    assert states.dtype == t.bfloat16, f"the states should come back in the type of x (bfloat16 here), not {states.dtype}"
    assert last.dtype == t.float32, f"keep the running state in float32 (got {last.dtype}): in bfloat16, small decays round away"
    _close(last, _explicit_rg_lru(*half, None)[:, -1], "the last state for bfloat16 inputs (compute in float32 all the way; converting at the end is too late)")
    inputs = [z.clone().requires_grad_() for z in (x, log_a, write_gate)]
    rg_lru(*inputs, None)[0].sum().backward()
    assert all(z.grad is not None for z in inputs), "no gradient reaches x, log_a or write_gate, so the gates could never be trained"
    _check_learns_from_the_first_write(rg_lru(inputs[0], inputs[1], inputs[2], None)[0], inputs[0])
    print("All tests in `test_rg_lru` passed!")


def test_griffin_block(GriffinBlock):
    """Against Transformers' own recurrent block, with the same random weights."""
    from transformers import RecurrentGemmaConfig
    from transformers.models.recurrent_gemma.modeling_recurrent_gemma import RecurrentGemmaRecurrentBlock

    with t.random.fork_rng(devices=[]), t.no_grad():
        t.manual_seed(2)
        config = RecurrentGemmaConfig(hidden_size=24, num_attention_heads=3, intermediate_size=48, num_hidden_layers=3, vocab_size=11)
        reference, block = RecurrentGemmaRecurrentBlock(config, 0), GriffinBlock(config)
        for p in reference.parameters():
            p.copy_(t.randn(p.shape) * 0.5)
        block.load_state_dict(reference.state_dict())
        x = t.randn(2, 9, 24)
        expected, _ = reference(x, t.arange(9)[None], None, use_cache=False)
        result = block(x)
        assert isinstance(result, tuple) and len(result) == 2, "return the output and the new state"
        _close(result[0], expected, "output for a whole text, against Transformers")
        pieces, state = [], None
        for a, b in ((0, 1), (1, 3), (3, 9)):
            out, state = block(x[:, a:b], state)
            pieces.append(out)
            assert state[0].shape == (2, 24, 3), f"the first part of the state should hold the last 3 inputs, (2, 24, 3), got {tuple(state[0].shape)}"
            assert state[1].shape == (2, 24), f"the second part of the state should be the RG-LRU state, (2, 24), got {tuple(state[1].shape)}"
        _close(t.cat(pieces, 1), expected, "output for the same text read in pieces of 1, 2 and 6 tokens")
        out, _ = block.to(t.bfloat16)(x.to(t.bfloat16))
        assert out.dtype == t.bfloat16, f"with a bfloat16 input the output should be bfloat16, not {out.dtype}"
    print("All tests in `test_griffin_block` passed!")


def test_hold_time(hold_time):
    keep = t.tensor(  # one column per channel, one row per token; the keep factor of the writing token itself must not matter
        [
            [0.9, 0.9, 0.9, 0.9, 0.9],
            [0.01, 0.01, 0.01, 0.01, 0.01],  # the write happens here
            [0.4, 0.8, 0.99, 1.0, 0.6],
            [0.9, 0.7, 0.99, 1.0, 0.9],
            [0.9, 0.8, 0.99, 1.0, 0.9],
            [0.9, 0.9, 0.99, 0.3, 0.9],
        ]
    )
    actual = hold_time(keep.log(), 1)
    assert isinstance(actual, Tensor) and actual.shape == (5,), "return one number per channel"
    # what is left: 0.4 | 0.8, 0.56, 0.448 | 0.99 ... 0.96 | 1, 1, 1, 0.3 | 0.6, 0.54, 0.486
    expected = [1.0, 3.0, math.inf, 4.0, 3.0]
    assert actual.tolist() == expected, f"expected {expected}, got {actual.tolist()}"
    gen = t.Generator().manual_seed(6)
    log_a = -t.rand(40, 30, generator=gen) * t.rand(30, generator=gen) * 0.2
    for start in (0, 7, 39):
        expected = []
        for channel in range(30):
            left, answer = 1.0, math.inf
            for later in range(start + 1, 40):
                left *= math.exp(float(log_a[later, channel]))
                if left < 0.5:
                    answer = later - start
                    break
            expected.append(float(answer))
        assert hold_time(log_a, start).tolist() == expected, f"wrong for a random text with the write at token {start}"
    exactly_half = t.tensor([[1.0], [0.5], [0.9]], dtype=t.float64).log()
    assert hold_time(exactly_half, 0).tolist() == [2.0], "exactly half is left after one token, and less than half only after two: the answer is 2"
    print("All tests in `test_hold_time` passed!")


# ---------------------------------------------------------------------------------------------- Part 4
def _check_long_text_gradients(function, arguments: list[Tensor]) -> None:
    """On a long text the forget gates multiply up to e^-400 and e^400. Neither may reach the outputs or the gradients."""
    arguments = [x.clone().requires_grad_() for x in arguments]
    out = function(*arguments)
    assert out.isfinite().all(), "on a text of 200 tokens the outputs aren't finite: a gate was exponentiated on its own"
    out.sum().backward()
    assert all(x.grad is not None for x in arguments), "one of the inputs gets no gradient, so its gate could never be trained"
    assert all(x.grad.isfinite().all() for x in arguments), "on a text of 200 tokens a gradient isn't finite (see the Help dropdown)"


def test_slstm_memory(slstm_memory):
    gen = t.Generator().manual_seed(3)
    z = t.randn(2, 6, 4, generator=gen).tanh()
    log_i, log_f = t.randn(2, 6, 4, generator=gen) * 2, -t.rand(2, 6, 4, generator=gen)
    expected = t.zeros(2, 6, 4, dtype=t.float64)
    for now in range(6):
        weights = [(log_i[:, s].double() + log_f[:, s + 1 : now + 1].double().sum(1)).exp() for s in range(now + 1)]
        expected[:, now] = sum(w * z[:, s].double() for s, w in enumerate(weights)) / sum(weights)
    _close(slstm_memory(z, log_i, log_f), expected, "the weighted average of all writes so far")
    _close(slstm_memory(z, log_i + 200, log_f), expected, "adding 200 to every log input gate (the weights then overflow float32, their ratio doesn't)")
    strong = log_i.clone()
    strong[:, 4] += 30
    _close(slstm_memory(z, strong, log_f)[:, 4], z[:, 4], "a write with a huge input gate replaces everything before it")
    _check_long_text_gradients(slstm_memory, [t.randn(1, 200, 2, generator=gen), t.zeros(1, 200, 2), t.full((1, 200, 2), -2.0)])
    z = z.clone().requires_grad_()
    _check_learns_from_the_first_write(slstm_memory(z, log_i, log_f), z)
    print("All tests in `test_slstm_memory` passed!")


def test_mlstm_memory(mlstm_memory):
    gen = t.Generator().manual_seed(4)
    new = lambda *shape: t.randn(*shape, generator=gen)
    q, k, v = new(2, 6, 4) * 2, new(2, 6, 4) * 2, new(2, 6, 3)
    log_i, log_f = -t.rand(2, 6, generator=gen), -t.rand(2, 6, generator=gen)
    for scale, name in ((1.0, "the matrix memory"), (0.05, "the matrix memory with tiny keys (the normaliser must not go below 1)")):
        expected, floored = t.zeros(2, 6, 3, dtype=t.float64), []
        for b in range(2):
            C, n = t.zeros(3, 4, dtype=t.float64), t.zeros(4, dtype=t.float64)
            for now in range(6):
                key, value, query = (scale * k[b, now]).double() / 2.0, v[b, now].double(), q[b, now].double()  # 2 = sqrt(4)
                C = log_f[b, now].double().exp() * C + log_i[b, now].double().exp() * t.outer(value, key)
                n = log_f[b, now].double().exp() * n + log_i[b, now].double().exp() * key
                floored.append(float(n @ query))
                expected[b, now] = C @ query / max(abs(float(n @ query)), 1.0)
        assert scale < 1 or (min(floored) < -1 and max(floored) > 1)
        _close(mlstm_memory(q, scale * k, v, log_i, log_f), expected, name)
    _check_long_text_gradients(mlstm_memory, [new(1, 200, 4), new(1, 200, 4), new(1, 200, 3), t.zeros(1, 200), t.full((1, 200), -2.0)])
    q, k, v, short = new(1, 1, 9) * 0.3, new(1, 1, 9), new(1, 1, 3), t.zeros(1, 1)
    agreement = (q * k).sum(-1, keepdim=True) / 3.0  # 3 = sqrt(9)
    _close(mlstm_memory(q, k, v, short, short), agreement * v / agreement.abs().clamp_min(1), "one write with keys of width 9 (divide by the square root of the width, whatever it is)")
    q, k, v = new(1, 6, 4), new(1, 6, 4), new(1, 6, 3).requires_grad_()
    _check_learns_from_the_first_write(mlstm_memory(q, k, v, t.zeros(1, 6), t.full((1, 6), -0.1)), v)
    print("All tests in `test_mlstm_memory` passed!")


def test_hyena_operator(hyena_operator):
    gen = t.Generator().manual_seed(5)
    new = lambda *shape: t.randn(*shape, generator=gen)
    v, gate1, gate2, filter1, filter2 = new(2, 7, 3), new(2, 7, 3), new(2, 7, 3), new(7, 3), new(7, 3)

    def convolve(x: Tensor, f: Tensor) -> Tensor:
        out = t.zeros_like(x)
        for now, lag in itertools.product(range(x.shape[1]), repeat=2):
            if lag <= now:
                out[:, now] += f[lag] * x[:, now - lag]
        return out

    impulse, ones = t.zeros(1, 7, 3), t.ones(1, 7, 3)
    impulse[:, 5] = 1
    identity = t.zeros(7, 3)
    identity[0] = 1
    actual = hyena_operator(impulse, ones, ones, identity, filter2)
    assert actual[:, :5].abs().max() < 1e-4, "a write at token 5 shows up at earlier tokens: the end of the convolution wraps round to the start"
    _close(actual, convolve(impulse, filter2), "one write at token 5")
    _close(hyena_operator(v, gate1, gate2, filter1, filter2), gate2 * convolve(gate1 * convolve(v, filter1), filter2), "the whole operator")
    print("All tests in `test_hyena_operator` passed!")


def test_partner_table(partner_table):
    trained, partners, cores = [], ("nothing", "shift by one token", "RG-LRU", "attention"), {"RG-LRU": None}

    def train(layers, task, given_cores, **settings):
        assert given_cores is cores, "hand `cores` on to `train`"
        assert "device" in settings, "pass `device=device` to `train`: without it the toys train on the CPU, and the table takes hours"
        trained.append((tuple(layers), task))
        return tuple(layers), task

    def accuracy(toy, task, **settings):
        layers, trained_on = toy
        assert trained_on == task, f"a toy that was trained on {trained_on!r} is measured on {task!r}: use the same task for both"
        return [float(len(layers[0])), float(len(layers[1])), float(len(task))]  # tells which toy was measured on which task

    table = partner_table(partners, cores, train=train, accuracy=accuracy)
    expected = {}
    for partner in partners:
        for task, place in (("next door", "under"), ("next door", "over"), ("under a heading", "under")):
            layers = (partner, "attention") if place == "under" else ("attention", partner)
            expected[task, partner, place] = accuracy((layers, task), task)
    assert ("under a heading", "RG-LRU", "over") not in table, "on the second task, train only the partners under attention"
    assert set(table) == set(expected), f"missing entries: {sorted(set(expected) - set(table))}; too many: {sorted(set(table) - set(expected))}"
    for key, scores in expected.items():
        assert table[key] == scores, f"{key}: list the lower layer first, and measure on the task it was trained on"
    assert trained.count((("attention", "attention"), "next door")) == 1, "attention over attention is the same model as attention under attention: train it once"
    assert len(trained) == len(set(trained)) == 11, f"these four partners need 11 different trainings, not {len(trained)}"
    print("All tests in `test_partner_table` passed!")
