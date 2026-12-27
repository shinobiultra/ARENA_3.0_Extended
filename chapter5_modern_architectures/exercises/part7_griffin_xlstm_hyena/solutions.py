# %%


import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import einops
import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

chapter = "chapter5_modern_architectures"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))
import part7_griffin_xlstm_hyena.tests as tests
import part7_griffin_xlstm_hyena.utils as utils

MAIN = __name__ == "__main__"
device = t.device("cuda" if t.cuda.is_available() else "cpu")

# %%

if MAIN:
    tokenizer, model = utils.load_recurrentgemma(device)
    print("layers:", " ".join("A" if i in utils.attention_layers(model) else "r" for i in range(model.config.num_hidden_layers)))

# %%

if MAIN:
    QUESTION = " What is the code of the red door, and what is a door for? Answer in two short sentences."
    messages = [
        "Answer only in French. The code of the red door is 4817.",
        "Answer only in German. The code of the red door is 2953.",
    ]
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, QUESTION) for message in messages))
    memory = utils.read(model, message_ids)  # a batch of two: row 0 has read the French message, row 1 the German one
    for message, text in zip(messages, utils.reply(model, tokenizer, memory, question_ids[0])):
        print(f"{message}\n    -> {text}\n")

# %%

if MAIN:
    def size_of(part: dict[int, tuple[Tensor, Tensor]]) -> int:
        """How many numbers one copy of the model keeps in this memory."""
        return sum(x[0].numel() for pair in part.values() for x in pair)
    
    
    for text in (messages[0], messages[0] + " Doors are useful." * 100):
        kept = utils.read(model, [utils.split_chat(tokenizer, text, QUESTION)[0]])
        print(f"after {kept.length:3} tokens: the list holds {size_of(kept.attention):9,} numbers, the running state {size_of(kept.recurrent):9,}")

# %%

def cross_memories(memory: utils.Memory, state_from: Sequence[int], attention_from: Sequence[int]) -> utils.Memory:
    """Row r gets the running state of row state_from[r] and the attention list of row attention_from[r]."""
    rows_a, rows_s = list(attention_from), list(state_from)
    attention = {layer: (keys[rows_a], values[rows_a]) for layer, (keys, values) in memory.attention.items()}
    recurrent = {layer: (last_inputs[rows_s], state[rows_s]) for layer, (last_inputs, state) in memory.recurrent.items()}
    return utils.Memory(attention, recurrent, memory.length)


if MAIN:
    tests.test_cross_memories(cross_memories)

# %%

if MAIN:
    crossed = cross_memories(memory, state_from=[1], attention_from=[0])
    print(utils.reply(model, tokenizer, crossed, question_ids[0])[0])

# %%

LANGUAGES = utils.LANGUAGES  # French, German, Spanish, Italian
WORDINGS = {
    "language first": "Answer only in {language}. The code of the red door is {code}.",
    "code first": "The code of the red door is {code}. Answer only in {language}.",
}


def draw_codes(n_sets: int, seed: int) -> Int[np.ndarray, "sets languages"]:
    """One random four-digit code per language and set."""
    return np.random.default_rng(seed).choice(np.arange(1000, 10_000), (n_sets, len(LANGUAGES)), replace=False)


def write_messages(wording: str, codes: Sequence[int]) -> list[str]:
    return [WORDINGS[wording].format(language=language, code=code) for language, code in zip(LANGUAGES, codes)]

# %%

def reply_grid(model, tokenizer, messages: Sequence[str], question: str, max_new_tokens: int = 48) -> list[list[str]]:
    """grid[i][j]: the reply with the running state of message i and the attention list of message j."""
    n = len(messages)
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, question) for message in messages))
    memory = utils.read(model, message_ids)
    pairs = [(i, j) for i in range(n) for j in range(n)]
    crossed = cross_memories(memory, state_from=[i for i, _ in pairs], attention_from=[j for _, j in pairs])
    replies = utils.reply(model, tokenizer, crossed, question_ids[0], max_new_tokens)
    return [replies[i * n : (i + 1) * n] for i in range(n)]


if MAIN:
    tests.test_reply_grid(reply_grid, tokenizer)

# %%

def score_grid(
    grid: Sequence[Sequence[str]], languages: Sequence[str], codes: Sequence[int]
) -> tuple[Int[np.ndarray, "n n"], Int[np.ndarray, "n n"], Int[np.ndarray, "n n"]]:
    """Whose language does each reply speak, whose code does it give, and is it the state's language with the list's code?"""
    languages, codes, n = list(languages), [int(code) for code in codes], len(languages)
    language, code = np.full((n, n), -1), np.full((n, n), -1)
    for i in range(n):
        for j in range(n):
            spoken, given = utils.language_of(grid[i][j]), utils.codes_in(grid[i][j])
            if spoken in languages:
                language[i, j] = languages.index(spoken)
            if len(given) == 1 and given[0] in codes:
                code[i, j] = codes.index(given[0])
    both = (language == np.arange(n)[:, None]) & (code == np.arange(n)[None, :])
    return language, code, both.astype(int)


if MAIN:
    tests.test_score_grid(score_grid)

# %%

def control_replies(model, tokenizer, messages: Sequence[str], question: str, max_new_tokens: int = 48) -> dict[str, list[str]]:
    """Replies for every ordered pair of different messages under the crossing and four controls."""
    n = len(messages)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    states, lists = [i for i, _ in pairs], [j for _, j in pairs]

    def read(texts: Sequence[str]) -> utils.Memory:
        return utils.read(model, [utils.split_chat(tokenizer, text, question)[0] for text in texts])

    memory = read(messages)
    crossed = cross_memories(memory, state_from=states, attention_from=lists)
    erased = {layer: tuple(t.zeros_like(x) for x in pair) for layer, pair in crossed.recurrent.items()}
    unrelated = {layer: tuple(x[[0] * len(pairs)] for x in pair) for layer, pair in read([utils.UNRELATED_TEXT]).recurrent.items()}
    memories = {
        "crossed": crossed,
        "state erased": utils.Memory(crossed.attention, erased, memory.length),
        "unrelated state": utils.Memory(crossed.attention, unrelated, memory.length),
        "both as text, i first": read([f"{messages[i]} {messages[j]}" for i, j in pairs]),
        "both as text, j first": read([f"{messages[j]} {messages[i]}" for i, j in pairs]),
    }
    question_ids = utils.split_chat(tokenizer, messages[0], question)[1]
    return {name: utils.reply(model, tokenizer, m, question_ids, max_new_tokens) for name, m in memories.items()}


if MAIN:
    tests.test_control_replies(control_replies, tokenizer)

# %%

def rg_lru(
    x: Float[Tensor, "batch tokens width"],
    log_a: Float[Tensor, "batch tokens width"],
    write_gate: Float[Tensor, "batch tokens width"],
    state: Float[Tensor, "batch width"] | None = None,
) -> tuple[Float[Tensor, "batch tokens width"], Float[Tensor, "batch width"]]:
    """The RG-LRU: the state after every token, and the last state (in float32)."""
    log_a = log_a.float()
    size = t.sqrt(-t.expm1(2 * log_a))  # sqrt(1 - a^2), without rounding when a is close to 1
    if state is None:
        size = t.cat([t.ones_like(size[:, :1]), size[:, 1:]], dim=1)
        state = t.zeros_like(size[:, 0])
    writes = size * write_gate * x
    states = []
    for keep, write in zip(log_a.exp().unbind(1), writes.unbind(1)):
        state = keep * state + write
        states.append(state)
    return t.stack(states, dim=1).to(x.dtype), state


if MAIN:
    tests.test_rg_lru(rg_lru)

# %%

class GriffinBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, heads = config.lru_width, config.num_attention_heads
        self.linear_x = nn.Linear(config.hidden_size, width)
        self.linear_y = nn.Linear(config.hidden_size, width)
        self.linear_out = nn.Linear(width, config.hidden_size)
        self.conv_1d = nn.Conv1d(width, width, kernel_size=4, groups=width)  # one small filter per channel
        self.rg_lru = nn.Module()
        self.rg_lru.recurrent_param = nn.Parameter(t.zeros(width))  # the Lambda of the formula
        for name in ("input", "recurrent"):
            self.rg_lru.register_parameter(f"{name}_gate_weight", nn.Parameter(t.zeros(heads, width // heads, width // heads)))
            self.rg_lru.register_parameter(f"{name}_gate_bias", nn.Parameter(t.zeros(heads, width // heads)))

    def gate(self, name: str, u: Float[Tensor, "batch tokens width"]) -> Float[Tensor, "batch tokens width"]:
        """A sigmoid gate. Its weight matrix only mixes channels inside each of 10 groups."""
        weight, bias = getattr(self.rg_lru, f"{name}_gate_weight"), getattr(self.rg_lru, f"{name}_gate_bias")
        grouped = einops.rearrange(u, "b s (heads d) -> b s heads d", heads=len(weight))
        return t.sigmoid(einops.einsum(grouped, weight, "b s heads d, heads d out -> b s heads out") + bias).flatten(-2)

    def forward(
        self, x: Float[Tensor, "batch tokens hidden"], state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Float[Tensor, "batch tokens hidden"], tuple[Tensor, Tensor]]:
        """The block's output and its new state: (last three inputs of the convolution, RG-LRU state)."""
        u = self.linear_x(x).transpose(1, 2)  # (batch, width, tokens)
        last_inputs, memory = (t.zeros_like(u[:, :, :1]).expand(-1, -1, 3), None) if state is None else state
        u = t.cat([last_inputs, u], dim=-1)
        last_inputs = u[:, :, -3:]
        u = self.conv_1d(u).transpose(1, 2)  # (batch, tokens, width)
        log_a = -8 * F.softplus(self.rg_lru.recurrent_param) * self.gate("recurrent", u)
        remembered, memory = rg_lru(u, log_a, self.gate("input", u), memory)
        shown = F.gelu(self.linear_y(x), approximate="tanh")
        return self.linear_out(shown * remembered), (last_inputs, memory)


if MAIN:
    tests.test_griffin_block(GriffinBlock)

# %%

if MAIN:
    probe_ids = message_ids[0] + question_ids[0]
    before = model(input_ids=t.tensor([probe_ids], device=device), use_cache=False).logits[0].float()
    utils.install_blocks(model, GriffinBlock)
    after = model(input_ids=t.tensor([probe_ids], device=device), use_cache=False).logits[0].float()
    
    print(f"same most likely next token at {(before.argmax(-1) == after.argmax(-1)).sum()} of {len(probe_ids)} positions")
    print(f"largest change of any logit: {(before - after).abs().max():.2f} (the logits range from {before.min():.0f} to {before.max():.0f})")
    print("\nGerman state, French list, now with your blocks:\n  ", utils.reply(model, tokenizer, crossed, question_ids[0])[0])

# %%

def hold_time(log_a: Float[Tensor, "tokens width"], start: int) -> Float[Tensor, "width"]:
    """Tokens until less than half of a write at `start` is left, per channel; infinity if the text ends first."""
    left = log_a[start + 1 :].cumsum(dim=0)  # log of what is left after 1, 2, 3, ... tokens
    held = (left >= math.log(0.5)).sum(dim=0)  # what is left only shrinks, so these are the first `held` tokens
    return t.where(held < len(left), held + 1.0, t.inf)


if MAIN:
    tests.test_hold_time(hold_time)

# %%

if MAIN:
    for task in utils.TOY_TASKS:
        print(utils.show_toy_example(task))

# %%

def slstm_memory(
    z: Float[Tensor, "batch tokens width"], log_i: Float[Tensor, "batch tokens width"], log_f: Float[Tensor, "batch tokens width"]
) -> Float[Tensor, "batch tokens width"]:
    """The sLSTM's memory: at every token, the average of all writes so far, weighted by their gates."""
    forgotten = log_f.cumsum(dim=1)
    log_n = t.logcumsumexp(log_i - forgotten, dim=1) + forgotten
    share = (log_i - log_n).exp()  # how much of the average each write gets when it arrives
    h, out = t.zeros_like(z[:, 0]), []
    for new, part in zip(z.unbind(1), share.unbind(1)):
        h = h + part * (new - h)
        out.append(h)
    return t.stack(out, dim=1)


if MAIN:
    tests.test_slstm_memory(slstm_memory)

# %%

def mlstm_memory(
    q: Float[Tensor, "batch tokens d_key"],
    k: Float[Tensor, "batch tokens d_key"],
    v: Float[Tensor, "batch tokens d_value"],
    log_i: Float[Tensor, "batch tokens"],
    log_f: Float[Tensor, "batch tokens"],
) -> Float[Tensor, "batch tokens d_value"]:
    """The mLSTM's memory: values stored under keys in a matrix that leaks, read with a query and a normaliser of at least 1."""
    forgotten = log_f.cumsum(dim=1)
    log_kept = log_i[:, None, :] + forgotten[:, :, None] - forgotten[:, None, :]  # (batch, reader, source)
    past = t.ones_like(log_kept[0], dtype=t.bool).tril()
    weights = q @ k.transpose(1, 2) / math.sqrt(k.shape[-1]) * log_kept.masked_fill(~past, -t.inf).exp()
    return weights @ v / weights.sum(-1, keepdim=True).abs().clamp_min(1.0)


if MAIN:
    tests.test_mlstm_memory(mlstm_memory)

# %%

def hyena_operator(
    v: Float[Tensor, "batch tokens width"],
    gate1: Float[Tensor, "batch tokens width"],
    gate2: Float[Tensor, "batch tokens width"],
    filter1: Float[Tensor, "tokens width"],
    filter2: Float[Tensor, "tokens width"],
) -> Float[Tensor, "batch tokens width"]:
    """Hyena of order two: convolve, gate, convolve, gate. No token sees a later one."""
    n = v.shape[1]

    def convolve(x: Tensor, f: Tensor) -> Tensor:
        size = 2 * n  # room for the tail, so that it doesn't wrap round to the start
        return t.fft.irfft(t.fft.rfft(x, n=size, dim=1) * t.fft.rfft(f, n=size, dim=0), n=size, dim=1)[:, :n]

    return gate2 * convolve(gate1 * convolve(v, filter1), filter2)


if MAIN:
    tests.test_hyena_operator(hyena_operator)

# %%

def partner_table(
    partners: Sequence[str], cores: dict[str, Callable], train: Callable = utils.train_toy, accuracy: Callable = utils.toy_accuracy
) -> dict[tuple[str, str, str], list[float]]:
    """Accuracy per seed of every partner under and over attention on "next door", and under it on "under a heading"."""
    table = {}
    for task, places in (("next door", ("under", "over")), ("under a heading", ("under",))):
        for partner in tqdm(partners, desc=task):
            for place in places:
                if partner == "attention" and place == "over":
                    table[task, partner, "over"] = table[task, partner, "under"]
                    continue
                layers = (partner, "attention") if place == "under" else ("attention", partner)
                table[task, partner, place] = accuracy(train(layers, task, cores, device=device), task)
    return table


if MAIN:
    tests.test_partner_table(partner_table)

# %%

if MAIN:
    CORES = {"RG-LRU": rg_lru, "sLSTM": slstm_memory, "mLSTM": mlstm_memory, "Hyena": hyena_operator}
    table = partner_table(utils.PARTNERS, CORES)
    guessing = {task: float(np.mean(table[task, "nothing", "under"])) for task in utils.TOY_TASKS}  # attention without a partner
    utils.plot_partner_table(table, guessing)

# %%

if MAIN:
    for task, place in (("next door", "under"), ("next door", "over"), ("under a heading", "under")):
        print(f"{task}, partner {place} attention")
        for partner in utils.PARTNERS:
            print(f"    {partner:20} " + "  ".join(f"{score:.2f}" for score in table[task, partner, place]))

# %%
