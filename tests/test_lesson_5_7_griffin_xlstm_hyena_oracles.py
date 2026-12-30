"""5.7 Griffin, xLSTM and Hyena: the exercise tests accept correct answers written another way and reject plausible wrong ones (tiny CPU fixtures)."""

from __future__ import annotations

import importlib
import inspect
import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
EXERCISES = ROOT / "chapter5_modern_architectures" / "exercises"
if str(EXERCISES) not in sys.path:
    sys.path.append(str(EXERCISES))

S = importlib.import_module("part7_griffin_xlstm_hyena.solutions")
T = importlib.import_module("part7_griffin_xlstm_hyena.tests")
U = importlib.import_module("part7_griffin_xlstm_hyena.utils")
NAMES = {"test_griffin_block": "GriffinBlock"}


class WordTokenizer:
    """A stand-in for the gated tokenizer: one token per word, digit, space or sign, so messages of one form are equally long, as in the lesson."""

    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        return type("Encoding", (), {"input_ids": [10 + zlib.crc32(piece.encode()) % 200_000 for piece in re.findall(r"\d|[^\W\d]+|\W", text)]})()

    def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=True):
        return f"<{turns[0]['content']}>"

    def convert_tokens_to_ids(self, token):
        return 2

    def batch_decode(self, tokens, skip_special_tokens=True):
        return [" ".join(str(int(token)) for token in row) for row in tokens]


@pytest.fixture(autouse=True)
def _four_threads():
    before = t.get_num_threads()
    t.set_num_threads(min(4, before))
    yield
    t.set_num_threads(before)


def run(test_name: str, answer=None) -> None:
    test = getattr(T, test_name)
    answer = answer if answer is not None else getattr(S, NAMES.get(test_name, test_name.removeprefix("test_")))
    more = [WordTokenizer()] if "tokenizer" in inspect.signature(test).parameters else []
    test(answer, *more)


ALL_TESTS = [name for name, _ in inspect.getmembers(T, inspect.isfunction) if name.startswith("test_")]


@pytest.mark.parametrize("name", ALL_TESTS)
def test_solutions_pass(name):
    run(name)


def test_every_lesson_test_is_called_in_the_notebook():
    source = (EXERCISES / "part7_griffin_xlstm_hyena" / "solutions.py").read_text()
    missing = [name for name in ALL_TESTS if f"tests.{name}(" not in source]
    assert not missing


# ------------------------------------------------------------------------------------------------ correct, written another way
def cross_with_a_loop(memory, state_from, attention_from):
    rows = lambda x, index: t.cat([x[i : i + 1] for i in index])
    attention = {k: tuple(rows(x, attention_from) for x in pair) for k, pair in memory.attention.items()}
    recurrent = {k: tuple(rows(x, state_from) for x in pair) for k, pair in memory.recurrent.items()}
    return U.Memory(attention, recurrent, memory.length)


def score_with_dicts(grid, languages, codes):
    n = len(languages)
    speaks, gives = {name: k for k, name in enumerate(languages)}, {int(code): k for k, code in enumerate(codes)}
    language = np.array([[speaks.get(U.language_of(text), -1) for text in row] for row in grid])
    code = np.array([[gives.get(U.codes_in(text)[0], -1) if len(U.codes_in(text)) == 1 else -1 for text in row] for row in grid])
    return language, code, np.array([[int(language[i, j] == i and code[i, j] == j) for j in range(n)] for i in range(n)])


def split_one_message_at_a_time(model, tokenizer, told, not_told, question, max_new_tokens=48):
    ids = lambda text: U.split_chat(tokenizer, text, question)[0]
    ask = U.split_chat(tokenizer, told[0], question)[1]
    a, b = [U.read(model, [ids(m)]) for m in told], [U.read(model, [ids(m)]) for m in not_told]
    n = len(told)
    donors = {
        "both": [(a[i].recurrent, a[i + 1 - n]) for i in range(n)],
        "the state only": [(a[i].recurrent, b[i]) for i in range(n)],
        "the list only": [(b[i].recurrent, a[i]) for i in range(n)],
        "the list only, state erased": [({k: (x * 0, y * 0) for k, (x, y) in a[i].recurrent.items()}, a[i]) for i in range(n)],
        "neither": [(b[i].recurrent, b[i]) for i in range(n)],
    }
    answer = lambda state, donor: U.reply(model, tokenizer, U.Memory(donor.attention, state, donor.length), ask, max_new_tokens)[0]
    return {name: [answer(*pair) for pair in pairs] for name, pairs in donors.items()}


def paste_with_a_mask(into, source, positions):
    mask = t.zeros(into.length, dtype=t.bool)
    mask[t.as_tensor(list(positions), dtype=t.long)] = True
    choose = lambda old, new: t.where(mask[None, None, :, None], new, old)
    return U.Memory({k: tuple(choose(x, y) for x, y in zip(pair, source.attention[k])) for k, pair in into.attention.items()}, into.recurrent, into.length)


def paste_in_place(into, source, positions):
    for layer, pair in into.attention.items():
        for x, y in zip(pair, source.attention[layer]):
            x[:, :, list(positions)] = y[:, :, list(positions)]
    return into


def hold_time_with_a_loop(log_a, start):
    left, answer = t.zeros(log_a.shape[1]), t.full((log_a.shape[1],), t.inf)
    for later in range(start + 1, len(log_a)):
        left = left + log_a[later]
        answer = t.where(answer.isinf() & (left < math.log(0.5)), float(later - start), answer)
    return answer


def rg_lru_as_a_table(x, log_a, write_gate, state=None):
    """Every weight at once instead of a loop."""
    kind, (x, log_a, write_gate) = x.dtype, (z.float() for z in (x, log_a, write_gate))
    size = (1 - (2 * log_a).exp()).sqrt()
    if state is None:
        size = t.where((t.arange(x.shape[1]) == 0)[None, :, None], t.ones(()), size)
    total = log_a.cumsum(1)
    past = t.ones(x.shape[1], x.shape[1], dtype=t.bool).tril()[None, :, :, None]
    weights = (total[:, :, None] - total[:, None]).masked_fill(~past, -t.inf).exp()
    out = (weights * (size * write_gate * x)[:, None]).sum(2)
    if state is not None:
        out = out + total.exp() * state[:, None]
    return out.to(kind), out[:, -1]


class BlockTokenByToken(S.GriffinBlock):
    def forward(self, x, state=None):
        out = []
        for one in x.split(1, dim=1):
            y, state = super().forward(one, state)
            out.append(y)
        return t.cat(out, 1), state


def slstm_with_logaddexp(z, log_i, log_f):
    h, log_n, out = t.zeros_like(z[:, 0]), t.full_like(z[:, 0], -t.inf), []
    for step in range(z.shape[1]):
        log_n = t.logaddexp(log_f[:, step] + log_n, log_i[:, step])
        h = h + (log_i[:, step] - log_n).exp() * (z[:, step] - h)
        out.append(h)
    return t.stack(out, 1)


def slstm_with_the_papers_stabiliser(z, log_i, log_f):
    c = n = t.zeros_like(z[:, 0])
    m, out = t.full_like(c, -1e9), []
    for step in range(z.shape[1]):
        new_m = t.maximum(log_f[:, step] + m, log_i[:, step])
        forget, write = (log_f[:, step] + m - new_m).exp(), (log_i[:, step] - new_m).exp()
        c, n, m = forget * c + write * z[:, step], forget * n + write, new_m
        out.append(c / n)
    return t.stack(out, 1)


def mlstm_step_by_step(q, k, v, log_i, log_f):
    k = k / math.sqrt(k.shape[-1])
    C, n, out = t.zeros(len(q), v.shape[-1], k.shape[-1]), t.zeros(len(q), k.shape[-1]), []
    for s in range(q.shape[1]):
        forget, write = log_f[:, s].exp(), log_i[:, s].exp()
        C = forget[:, None, None] * C + write[:, None, None] * v[:, s, :, None] * k[:, s, None, :]
        n = forget[:, None] * n + write[:, None] * k[:, s]
        out.append(t.einsum("bvk,bk->bv", C, q[:, s]) / (n * q[:, s]).sum(-1).abs().clamp_min(1)[:, None])
    return t.stack(out, 1)


def hyena_with_direct_sums(v, gate1, gate2, filter1, filter2):
    def convolve(x, f):
        n = x.shape[1]
        lag = t.arange(n)[:, None] - t.arange(n)[None]
        return t.einsum("tsc,bsc->btc", f[lag.clamp_min(0)] * (lag >= 0)[..., None], x)

    return gate2 * convolve(gate1 * convolve(v, filter1), filter2)


def table_with_under_first(partners, cores, train=U.train_toy, accuracy=U.toy_accuracy):
    score = lambda layers, task: accuracy(train(layers, task, cores, device=S.device), task)
    table = {(task, p, "under"): score((p, "attention"), task) for task in U.TOY_TASKS for p in partners}
    for p in partners:
        table["next door", p, "over"] = table["next door", p, "under"] if p == "attention" else score(("attention", p), "next door")
    return table


CORRECT = {
    "test_cross_memories": [cross_with_a_loop],
    "test_score_grid": [score_with_dicts],
    "test_split_instruction": [split_one_message_at_a_time],
    "test_paste_entries": [paste_with_a_mask],
    "test_rg_lru": [rg_lru_as_a_table],
    "test_griffin_block": [BlockTokenByToken],
    "test_hold_time": [hold_time_with_a_loop],
    "test_slstm_memory": [slstm_with_logaddexp, slstm_with_the_papers_stabiliser],
    "test_mlstm_memory": [mlstm_step_by_step],
    "test_hyena_operator": [hyena_with_direct_sums],
    "test_partner_table": [table_with_under_first],
}


@pytest.mark.parametrize("name, answer", [(name, answer) for name, answers in CORRECT.items() for answer in answers], ids=lambda x: getattr(x, "__name__", x))
def test_other_correct_answers_pass(name, answer):
    run(name, answer)


# ------------------------------------------------------------------------------------------------ plausible and wrong
def edited(function, *changes: tuple[str, str]):
    """The solution with a small mistake put into its source."""
    source = inspect.cleandoc("\n" + inspect.getsource(function)) if inspect.isfunction(function) else inspect.getsource(function)
    for old, new in changes:
        assert source.count(old) >= 1, f"{function.__name__} no longer contains {old!r}"
        source = source.replace(old, new)
    names = dict(vars(S))
    exec("from __future__ import annotations\n" + source, names)  # noqa: S102 - our own solution text
    return names[function.__name__]


def donors_changed_in_place(memory, state_from, attention_from):
    for part, index in ((memory.attention, attention_from), (memory.recurrent, state_from)):
        for layer, pair in part.items():
            for x in pair:
                x.data = x[index]
    return memory


WRONG = {
    "test_cross_memories": {
        "keys without values": lambda: edited(S.cross_memories, ("values[rows_a])", "values[rows_s])")),
        "state without the convolution's inputs": lambda: edited(S.cross_memories, ("last_inputs[rows_s]", "last_inputs[rows_a]")),
        "donors exchanged": lambda: lambda memory, s, a: S.cross_memories(memory, a, s),
        "donors changed in place": lambda: donors_changed_in_place,
    },
    "test_score_grid": {
        "codes only as a list": lambda: edited(S.score_grid, ("[int(code) for code in codes]", "codes")),
        "codes that nobody has are dropped first": lambda: edited(S.score_grid, ("utils.codes_in(grid[i][j])", "[c for c in utils.codes_in(grid[i][j]) if c in codes]")),
        "first code counts": lambda: edited(S.score_grid, ("len(given) == 1", "len(given) >= 1")),
        "code of the state's message": lambda: edited(S.score_grid, ("np.arange(n)[None, :]", "np.arange(n)[:, None]")),
        "language or code": lambda: edited(S.score_grid, (") & (code", ") | (code")),
        "unknown counted as the first message": lambda: edited(S.score_grid, ("np.full((n, n), -1), np.full((n, n), -1)", "np.full((n, n), 0), np.full((n, n), 0)")),
    },
    "test_split_instruction": {
        "the two one-sided conditions exchanged": lambda: edited(
            S.split_instruction, ('"the state only": cross_memories(memory, state_from=here, attention_from=without)', '"the state only": cross_memories(memory, state_from=without, attention_from=here)')
        ),
        "written for three messages": lambda: edited(S.split_instruction, ("n = len(told)", "n = 3"), ("[*told, *not_told]", "[*told[:3], *not_told[:3]]")),
        "only the RG-LRU's state erased": lambda: edited(S.split_instruction, ("tuple(t.zeros_like(x) for x in pair)", "(pair[0], t.zeros_like(pair[1]))")),
        "list erased instead of the state": lambda: edited(
            S.split_instruction, ("utils.Memory(only_list.attention, zeros, only_list.length)", "utils.Memory({k: tuple(x * 0 for x in v) for k, v in only_list.attention.items()}, only_list.recurrent, only_list.length)")
        ),
        "both memories from one message": lambda: edited(S.split_instruction, ("[(i + 1) % n for i in range(n)]", "list(range(n))")),
    },
    "test_paste_entries": {
        "keys only": lambda: edited(S.paste_entries, ("zip(pasted, source.attention[layer])", "zip(pasted[:1], source.attention[layer])")),
        "changed in place": lambda: paste_in_place,
        "the other way round": lambda: lambda into, source, positions: S.paste_entries(source, into, positions),
        "the state comes along": lambda: edited(S.paste_entries, ("into.recurrent", "source.recurrent")),
    },
    "test_rg_lru": {
        "old state detached": lambda: _detached_rg_lru,
        "states before their write": lambda: lambda x, a, w, s=None: _states_before(*S.rg_lru(x, a, w, s), s),
        "bfloat16 inside, float32 at the end": lambda: lambda x, a, w, s=None: _coarse_rg_lru(x, a, w, s),
        "gates detached": lambda: lambda x, a, w, s=None: S.rg_lru(x, a.detach(), w.detach(), s),
        "no square root": lambda: edited(S.rg_lru, ("size = t.sqrt(-t.expm1(2 * log_a))", "size = t.ones_like(log_a)")),
        "first token with the square root": lambda: edited(S.rg_lru, ("size = t.cat([t.ones_like(size[:, :1]), size[:, 1:]], dim=1)", "pass")),
        "old state ignored": lambda: edited(S.rg_lru, ("if state is None:", "if True:")),
        "leak after the write": lambda: edited(S.rg_lru, ("state = keep * state + write", "state = keep * (state + write)")),
        "state in bfloat16": lambda: edited(S.rg_lru, ("log_a = log_a.float()", "pass")),
    },
    "test_griffin_block": {
        "convolution's inputs lost between pieces": lambda: edited(S.GriffinBlock, ("if state is None else state", "if state is None else (t.zeros_like(state[0]), state[1])")),
        "no GELU gate": lambda: edited(S.GriffinBlock, ("shown * remembered", "remembered")),
        "gates exchanged": lambda: edited(
            S.GriffinBlock, ('self.gate("recurrent", u)', 'self.gate("other", u)'), ('self.gate("input", u)', 'self.gate("recurrent", u)'), ('"other"', '"input"')
        ),
        "old state handed on": lambda: edited(S.GriffinBlock, ("remembered, memory = rg_lru(u, log_a, self.gate(\"input\", u), memory)", "remembered, _ = rg_lru(u, log_a, self.gate(\"input\", u), memory)\n        memory = _ if memory is None else memory")),
    },
    "test_hold_time": {
        "counts the writing token's own keep factor": lambda: edited(S.hold_time, ("start + 1 :", "start :")),
        "more than half instead of at least half": lambda: edited(S.hold_time, ("left >= math.log(0.5)", "left > math.log(0.5)")),
        "one token short": lambda: edited(S.hold_time, ("held + 1.0", "held + 0.0")),
        "never infinite": lambda: edited(S.hold_time, ("t.where(held < len(left), held + 1.0, t.inf)", "held + 1.0")),
        "half of one factor instead of the product": lambda: edited(S.hold_time, (".cumsum(dim=0)", "")),
    },
    "test_slstm_memory": {
        "gates detached": lambda: lambda z, i, f: S.slstm_memory(z, i.detach(), f.detach()),
        "old writes detached": lambda: lambda z, i, f: S.slstm_memory(t.cat([z[:, :-1].detach(), z[:, -1:]], 1), i, f),
        "no normaliser": lambda: lambda z, i, f: S.slstm_memory(z, i, f) * t.logcumsumexp(i - f.cumsum(1), 1).add(f.cumsum(1)).exp(),
        "gates exponentiated on their own": lambda: lambda z, i, f: _plain_slstm(z, i.exp(), f.exp()),
        "forget gate of the write itself": lambda: lambda z, i, f: S.slstm_memory(z, i + f, f),
        "no forgetting": lambda: lambda z, i, f: S.slstm_memory(z, i, f * 0),
    },
    "test_mlstm_memory": {
        "gates detached": lambda: lambda q, k, v, i, f: S.mlstm_memory(q, k, v, i.detach(), f.detach()),
        "no floor": lambda: edited(S.mlstm_memory, (".abs().clamp_min(1.0)", ".abs()")),
        "floor without the absolute value": lambda: edited(S.mlstm_memory, (".abs().clamp_min(1.0)", ".clamp_min(1.0)")),
        "divisor fixed at two": lambda: edited(S.mlstm_memory, ("math.sqrt(k.shape[-1])", "2.0")),
        "old writes detached": lambda: lambda q, k, v, i, f: S.mlstm_memory(q, k, t.cat([v[:, :-1].detach(), v[:, -1:]], 1), i, f),
        "keys not scaled": lambda: edited(S.mlstm_memory, (" / math.sqrt(k.shape[-1])", "")),
        "sees the future": lambda: edited(S.mlstm_memory, ("log_kept.masked_fill(~past, -t.inf).exp()", "log_kept.exp()")),
        "future removed after the exponential": lambda: edited(S.mlstm_memory, ("log_kept.masked_fill(~past, -t.inf).exp()", "log_kept.exp().tril()")),
    },
    "test_hyena_operator": {
        "circular": lambda: edited(S.hyena_operator, ("size = 2 * n", "size = n")),
        "gates exchanged": lambda: lambda v, g1, g2, f1, f2: S.hyena_operator(v, g2, g1, f1, f2),
        "both gates outside": lambda: lambda v, g1, g2, f1, f2: S.hyena_operator(v, t.ones_like(g1), g1 * g2, f1, f2),
    },
    "test_partner_table": {
        "no device": lambda: edited(S.partner_table, (", device=device", "")),
        "the shift left out": lambda: lambda partners, *args, **kw: S.partner_table([p for p in partners if "shift" not in p], *args, **kw),
        "places exchanged": lambda: edited(S.partner_table, ('if place == "under" else', 'if place != "under" else')),
        "attention trained twice": lambda: edited(S.partner_table, ('if partner == "attention" and place == "over":', "if False:")),
        "trained on the other task": lambda: edited(S.partner_table, ("train(layers, task, cores", 'train(layers, "under a heading" if task == "next door" else "next door", cores')),
        "trained on one task only": lambda: edited(S.partner_table, ("train(layers, task, cores", 'train(layers, "next door", cores')),
    },
}


def _states_before(states, last, old):
    first = t.zeros_like(states[:, :1]) if old is None else old[:, None].to(states.dtype)
    return t.cat([first, states[:, :-1]], 1), last


def _detached_rg_lru(x, log_a, write_gate, state=None):
    out = []
    for step in range(x.shape[1]):
        now = slice(step, step + 1)
        states, state = S.rg_lru(x[:, now], log_a[:, now], write_gate[:, now], None if state is None else state.detach())
        out.append(states)
    return t.cat(out, 1), state


def _coarse_rg_lru(x, log_a, write_gate, state=None):
    """Right in float32. With bfloat16 inputs the state is rounded to bfloat16 after every token and only converted at the end."""
    out = []
    for step in range(x.shape[1]):
        size = t.ones_like(log_a[:, step]) if state is None else (-t.expm1(2 * log_a[:, step])).sqrt()
        write = size * write_gate[:, step] * x[:, step]
        state = write if state is None else (log_a[:, step].exp() * state + write).to(x.dtype)
        out.append(state)
    return t.stack(out, 1), state.float()


def _plain_slstm(z, i, f):
    c = n = t.zeros_like(z[:, 0])
    out = []
    for step in range(z.shape[1]):
        c, n = f[:, step] * c + i[:, step] * z[:, step], f[:, step] * n + i[:, step]
        out.append(c / n)
    return t.stack(out, 1)


@pytest.mark.parametrize("name, mistake", [(name, mistake) for name, mistakes in WRONG.items() for mistake in mistakes])
def test_plausible_mistakes_fail(name, mistake):
    answer = WRONG[name][mistake]()
    with pytest.raises(AssertionError):  # a crash would mean that this file or the fixture is broken, not that the test caught the mistake
        run(name, answer)


def test_every_exercise_has_a_second_solution_and_three_mistakes():
    assert set(CORRECT) == set(WRONG) == set(ALL_TESTS)
    assert all(len(mistakes) >= 3 for mistakes in WRONG.values())
