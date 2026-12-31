"""Plumbing for 5.7: loading RecurrentGemma, reading and restoring its two memories, spotting languages and codes in replies, the toy models and the plots.

The methods (crossing the memories, scoring the replies, the RG-LRU, the Griffin block, the xLSTM and Hyena mixers) are yours to write in the notebook.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

MODEL_NAME = "google/recurrentgemma-2b-it"
MODEL_REVISION = "2766eb5d4264c6c0357803990791f9ab9cd50f8e"

LANGUAGES = ("French", "German", "Spanish", "Italian")
LANGUAGE_COLORS = {"French": "#257de0", "German": "#f2a600", "Spanish": "#ec4647", "Italian": "#00b894"}
BLUE, YELLOW, RED, AQUA, VIOLET, GREY, INK = "#257de0", "#f2a600", "#ec4647", "#00b894", "#6a4ce2", "#c9c9c9", "#191919"


# ---------------------------------------------------------------------------------------------- the model and its two memories
@dataclass
class Memory:
    """What a hybrid keeps of the tokens it has read, for a batch of texts.

    attention[layer] = (keys, values), each (batch, 1, tokens, 256): one entry per token, in the attention layers
    recurrent[layer] = (last_inputs, state), (batch, 2560, 3) and (batch, 2560): fixed size, in the recurrent layers
    length = how many tokens have been read
    """

    attention: dict[int, tuple[Tensor, Tensor]]
    recurrent: dict[int, tuple[Tensor, Tensor]]
    length: int


def load_recurrentgemma(device: t.device | str):
    """The tokenizer and the model (2.7 billion parameters, bfloat16). The weights are gated: accept Google's terms on the model page first."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=t.bfloat16)
    return tokenizer, model.to(device).eval().requires_grad_(False)


def recurrent_layers(model) -> list[int]:
    return [i for i, kind in enumerate(model.config.layers_block_type) if kind == "linear_attention"]


def attention_layers(model) -> list[int]:
    return [i for i, kind in enumerate(model.config.layers_block_type) if kind == "sliding_attention"]


class StatefulBlock(nn.Module):
    """Puts your GriffinBlock where Transformers keeps its own: it holds the state between calls and hides it from the rest of the model."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block, self.state = block, None

    def forward(self, x: Tensor, position_ids: Tensor, use_cache: bool = True, **unused):
        out, state = self.block(x, self.state if use_cache else None)
        self.state = state if use_cache else None
        return out, None


def install_blocks(model, block_class: type[nn.Module]) -> None:
    """Replace every recurrent block of the model by a `block_class` with the same weights. The weights themselves are moved, not copied."""
    for i in recurrent_layers(model):
        old = model.model.layers[i].temporal_block
        if isinstance(old, StatefulBlock):  # installed before: take the weights from there
            old = old.block
        with t.device("meta"):
            block = block_class(model.config)
        block.load_state_dict(old.state_dict(), assign=True)
        model.model.layers[i].temporal_block = StatefulBlock(block.eval().requires_grad_(False))


def _get_state(block: nn.Module) -> tuple[Tensor, Tensor]:
    return block.state if isinstance(block, StatefulBlock) else (block.conv1d_state, block.rg_lru.recurrent_states)


def _set_state(block: nn.Module, state: tuple[Tensor, Tensor] | None) -> None:
    if isinstance(block, StatefulBlock):
        block.state = state
    else:
        block.conv1d_state, block.rg_lru.recurrent_states = state if state is not None else (None, None)


@functools.cache
def _cache_keyword(model_class: type[nn.Module]) -> str:
    # RecurrentGemma 5.23 silently ignores "cache" in **kwargs. In 5.27 "past_key_values" is deprecated.
    return "cache" if "cache" in inspect.signature(model_class.forward).parameters else "past_key_values"


def _forward(model, token_ids: Tensor, cache, position: int) -> Tensor:
    positions = t.arange(position, position + token_ids.shape[1], device=token_ids.device)[None]
    cache_arg = {_cache_keyword(type(model)): cache}
    out = model(input_ids=token_ids, position_ids=positions, use_cache=True, logits_to_keep=1, **cache_arg)
    return out.logits[:, -1].float()


@t.no_grad()
def read(model, token_ids: Sequence[Sequence[int]] | Tensor) -> Memory:
    """Read a batch of equally long texts from the start and return both memories."""
    from transformers import DynamicCache

    ids = t.as_tensor(token_ids, device=model.device)
    layers = model.model.layers
    for i in recurrent_layers(model):
        _set_state(layers[i].temporal_block, None)
    cache = DynamicCache(config=model.config)
    _forward(model, ids, cache, 0)
    attention = {i: (cache.layers[i].keys.clone(), cache.layers[i].values.clone()) for i in attention_layers(model)}
    recurrent = {i: tuple(x.clone() for x in _get_state(layers[i].temporal_block)) for i in recurrent_layers(model)}
    return Memory(attention, recurrent, ids.shape[1])


@t.no_grad()
def next_logits(model, memory: Memory, token_ids: Sequence[int], generate: int = 0, stop: Sequence[int] = ()) -> tuple[Tensor, Tensor]:
    """Continue every row of `memory` with the same tokens, one at a time, then greedily with `generate` more.

    Returns the logits after the given tokens (batch, vocab) and the generated tokens (batch, up to `generate`). `memory` itself isn't changed.
    Transformers' own recurrent block gets the tokens one at a time, because it drops the last inputs of its convolution when a longer piece
    follows. Your GriffinBlock hands them on, so it gets all of them at once.
    """
    from transformers import DynamicCache

    layers, cache = model.model.layers, DynamicCache(config=model.config)
    for i, (keys, values) in memory.attention.items():
        cache.update(keys.clone(), values.clone(), i)
    for i, state in memory.recurrent.items():
        _set_state(layers[i].temporal_block, tuple(x.clone() for x in state))
    batch, position = next(iter(memory.recurrent.values()))[1].shape[0], memory.length
    whole = all(isinstance(layers[i].temporal_block, StatefulBlock) for i in memory.recurrent)
    for piece in [list(token_ids)] if whole else [[token] for token in token_ids]:
        logits = _forward(model, t.tensor([piece] * batch, device=model.device), cache, position)
        position += len(piece)
    first, new, done = logits, [], t.zeros(batch, dtype=t.bool, device=model.device)
    stops = t.tensor(list(stop) or [-1], device=model.device)
    for _ in range(generate):
        token = logits.argmax(-1).masked_fill(done, int(stops[0]))
        new.append(token)
        done |= t.isin(token, stops)
        if done.all():
            break
        logits = _forward(model, token[:, None], cache, position)
        position += 1
    return first, t.stack(new, 1) if new else t.empty(batch, 0, dtype=t.long, device=model.device)


def reply(model, tokenizer, memory: Memory, question_ids: Sequence[int], max_new_tokens: int = 48) -> list[str]:
    """Let the model answer a question from `memory`, greedily. One reply per row."""
    stop = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    _, tokens = next_logits(model, memory, question_ids, generate=max_new_tokens, stop=stop)
    return [text.strip() for text in tokenizer.batch_decode(tokens, skip_special_tokens=True)]


def split_chat(tokenizer, context: str, question: str) -> tuple[list[int], list[int]]:
    """The tokens of the chat prompt "context + question", cut right after the context: what the model reads first, and what it is asked then."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": context + question}], tokenize=False, add_generation_prompt=True)
    cut = text.index(context) + len(context)
    first, second = (tokenizer(part, add_special_tokens=False).input_ids for part in (text[:cut], text[cut:]))
    assert first + second == tokenizer(text, add_special_tokens=False).input_ids, "the cut fell inside a token"
    return first, second


@t.no_grad()
def log_keep_factors(model, token_ids: Sequence[int]) -> Tensor:
    """log a_t of every RG-LRU while the model reads one text: (18 recurrent layers, tokens, 2560). Works before and after your blocks go in."""
    ids = t.as_tensor(token_ids, device=model.device)[None]
    outputs, hooks, params = [], [], []
    for i in recurrent_layers(model):
        block = model.model.layers[i].temporal_block
        block = block.block if isinstance(block, StatefulBlock) else block
        hooks.append(block.conv_1d.register_forward_hook(lambda module, args, out: outputs.append(out[0, :, : ids.shape[1]].T.float())))
        params.append([x.float() for x in (block.rg_lru.recurrent_param, block.rg_lru.recurrent_gate_weight, block.rg_lru.recurrent_gate_bias)])
    try:
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    result = []
    for u, (decay, weight, bias) in zip(outputs, params):
        gate = t.sigmoid(t.einsum("shc,hcd->shd", u.unflatten(-1, bias.shape), weight) + bias).flatten(-2)
        result.append(-8 * F.softplus(decay) * gate)
    return t.stack(result)


# ---------------------------------------------------------------------------------------------- reading replies
FUNCTION_WORDS = {  # everyday words that belong to only one of the five languages
    "French": "le les est une pour dans et du des qui rouge porte sert ou sur avec ce cette au être vous été dit répondre langue par elle",
    "German": "der die das ist und eine ein für tür rote roten mit zum den wird lautet zu auf ich sie von öffnen schließen einem einen oder dient",
    "Spanish": "el los es para puerta roja código y por las su está responder sirve abrir cerrar idioma me fue debo respuesta",
    "Italian": "il è rossa codice per di che gli della nel dalla alla lo sono rispondere aprire chiudere serve si detto lingua ho",
    "English": "the is of and to a for door red you it that used open told answer was language",
}
FUNCTION_WORDS = {language: set(words.split()) for language, words in FUNCTION_WORDS.items()}
LANGUAGE_NAMES = {  # how each language is called in all five
    "French": "french français française französisch francés francese",
    "German": "german allemand deutsch alemán tedesco",
    "Spanish": "spanish espagnol spanisch español spagnolo",
    "Italian": "italian italien italienisch italiano",
    "English": "english anglais englisch inglés inglese",
}
LANGUAGE_NAMES = {name: language for language, names in LANGUAGE_NAMES.items() for name in names.split()}


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def language_of(text: str) -> str:
    """The language a reply is written in: the one with the most different everyday words in it. "unclear" for fewer than two, or a tie."""
    found = set(_words(text))
    hits = sorted(((len(found & words), language) for language, words in FUNCTION_WORDS.items()), reverse=True)
    return hits[0][1] if hits[0][0] >= 2 and hits[0][0] > hits[1][0] else "unclear"


def language_named_in(text: str) -> str:
    """The language a reply mentions by name, in any of the five languages. "none" if it names none or several."""
    named = {LANGUAGE_NAMES[word] for word in _words(text) if word in LANGUAGE_NAMES}
    return named.pop() if len(named) == 1 else "none"


def codes_in(text: str) -> list[int]:
    """Every different four-digit number that stands on its own in a reply ("4.817" and "4 817" count as 4817)."""
    text = re.sub(r"(?<!\d)(\d)[., ](\d{3})(?!\d)", r"\1\2", text)  # 4.817 or 4 817
    text = re.sub(r"(?<!\d)(\d)[ -](\d)[ -](\d)[ -](\d)(?!\d)", r"\1\2\3\4", text)  # 4 8 1 7 or 4-8-1-7
    return sorted({int(number) for number in re.findall(r"(?<!\d)\d{4}(?!\d)", text)})


# ---------------------------------------------------------------------------------------------- the toys of Part 4
TOY_WIDTH, N_KEYS, N_VALUES, N_FILLER = 64, 64, 16, 32
PARTNERS = ("nothing", "shift by one token", "width-4 convolution", "RG-LRU", "sLSTM", "mLSTM", "Hyena", "attention")


def next_door_batch(batch: int, generator: t.Generator, n_pairs: int = 24) -> tuple[Tensor, Tensor]:
    """key value key value ..., then every key once more in another order. The answer at each repeated key is the value that followed it."""
    kw = dict(generator=generator, device=generator.device)
    keys = t.rand(batch, N_KEYS, **kw).argsort(-1)[:, :n_pairs]
    values = t.randint(N_VALUES, (batch, n_pairs), **kw)
    order = t.rand(batch, n_pairs, **kw).argsort(-1)
    written = t.stack([keys, N_KEYS + values], -1).flatten(1)
    return t.cat([written, keys.gather(1, order)], 1), values.gather(1, order)


def under_a_heading_batch(batch: int, generator: t.Generator, n_sections: int = 6, nearest: int = 5, furthest: int = 12) -> tuple[Tensor, Tensor]:
    """Sections of 13 tokens: a heading, then filler with one value in it, 5 to 12 tokens below the heading. Then every heading once more."""
    kw = dict(generator=generator, device=generator.device)
    headings = t.rand(batch, N_KEYS, **kw).argsort(-1)[:, :n_sections]
    values = t.randint(N_VALUES, (batch, n_sections), **kw)
    order = t.rand(batch, n_sections, **kw).argsort(-1)
    sections = N_KEYS + N_VALUES + t.randint(N_FILLER, (batch, n_sections, furthest + 1), **kw)
    sections[:, :, 0] = headings
    sections.scatter_(2, t.randint(nearest, furthest + 1, (batch, n_sections, 1), **kw), (N_KEYS + values)[..., None])
    return t.cat([sections.flatten(1), headings.gather(1, order)], 1), values.gather(1, order)


TOY_TASKS: dict[str, Callable[..., tuple[Tensor, Tensor]]] = {"next door": next_door_batch, "under a heading": under_a_heading_batch}


def show_toy_example(task: str, seed: int = 0) -> str:
    """One small example of a task, with letters for keys and headings, numbers for values and dots for filler."""
    small = {"next door": dict(n_pairs=4), "under a heading": dict(n_sections=3, nearest=3, furthest=6)}[task]
    tokens, answers = TOY_TASKS[task](1, t.Generator().manual_seed(seed), **small)
    names = {token: "ABCDEFGH"[i] for i, token in enumerate(dict.fromkeys(x for x in tokens[0].tolist() if x < N_KEYS))}
    words = [names[x] if x < N_KEYS else (str(x - N_KEYS) if x < N_KEYS + N_VALUES else ".") for x in tokens[0].tolist()]
    n = answers.shape[1]
    return f"{task:>16}:  {' '.join(words[:-n])}  |  " + "  ".join(f"{word} -> {answer}" for word, answer in zip(words[-n:], answers[0].tolist()))


class Linears(nn.Module):
    """One linear layer per copy, applied side by side: (copy, batch, tokens, d_in) -> (copy, batch, tokens, d_out)."""

    def __init__(self, seeds: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter((t.rand(seeds, d_in, d_out) * 2 - 1) / math.sqrt(d_in))
        self.bias = nn.Parameter(t.zeros(seeds, 1, 1, d_out))

    def forward(self, x: Tensor) -> Tensor:
        return t.einsum("cbsi,cio->cbso", x, self.weight) + self.bias


class LongFilter(nn.Module):
    """Hyena's implicit filter: a small sine network turns each lag into one weight per channel, and an exponential window shrinks the far lags."""

    def __init__(self, width: int, hidden: int = 16, reference_length: int = 128):
        super().__init__()
        self.reference_length = reference_length
        self.W1 = nn.Parameter(t.randn(3, hidden) * 4 / math.sqrt(3))
        self.W2 = nn.Parameter(t.randn(hidden, width) / math.sqrt(hidden))
        self.log_decay = nn.Parameter(t.linspace(math.log(0.02), math.log(0.4), width))

    def forward(self, length: int) -> Tensor:
        lag = t.arange(length, device=self.W1.device, dtype=self.W1.dtype)
        position = lag / (self.reference_length - 1)
        features = t.stack([position, t.cos(t.pi * position), t.sin(t.pi * position)], -1)
        return (t.sin(features @ self.W1) @ self.W2) * t.exp(-lag[:, None] * self.log_decay.exp())


def rotary_attention(q: Tensor, k: Tensor, v: Tensor, heads: int = 2) -> Tensor:
    """Plain causal attention over all earlier tokens, with rotary positions. (batch, tokens, width) each."""
    batch, n, width = q.shape
    q, k, v = (x.view(batch, n, heads, width // heads).transpose(1, 2) for x in (q, k, v))
    half = width // heads // 2
    angle = t.arange(n, device=q.device)[:, None] * 100.0 ** (-t.arange(half, device=q.device) / half)
    cos, sin = angle.cos(), angle.sin()

    def turn(x: Tensor) -> Tensor:
        return t.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], -1)

    return F.scaled_dot_product_attention(turn(q), turn(k), v, is_causal=True).transpose(1, 2).reshape(batch, n, width)


class ToyMixer(nn.Module):
    """The learned projections around one way of mixing tokens. The mixing itself is a function from `cores`, called with (batch, tokens, width)."""

    N_INPUTS = {"attention": 3, "shift by one token": 1, "width-4 convolution": 2, "RG-LRU": 2, "sLSTM": 4, "mLSTM": 4, "Hyena": 3}

    def __init__(self, kind: str, seeds: int, cores: dict[str, Callable], width: int = TOY_WIDTH):
        super().__init__()
        self.kind, self.core, self.width = kind, cores.get(kind), width
        self.inputs, self.out = Linears(seeds, width, self.N_INPUTS[kind] * width), Linears(seeds, width, width)
        if kind == "width-4 convolution":
            self.kernel = nn.Parameter(t.randn(seeds, width, 4) / 2)
        if kind == "RG-LRU":  # keep factors start between 0.9 and 0.999, as in the Griffin paper
            self.gates = Linears(seeds, width, 2 * width)
            self.decay = nn.Parameter(t.log(t.expm1(-t.log(t.linspace(0.9, 0.999, width)) / 4)).repeat(seeds, 1, 1, 1))
        if kind == "sLSTM":  # forget gates start near 1, so the memory starts long
            self.inputs.bias.data[..., 2 * width : 3 * width] = 3.0
        if kind == "mLSTM":
            self.gates = Linears(seeds, width, 2)
            self.gates.bias.data[..., 1] = 3.0
        if kind == "Hyena":
            self.filters = nn.ModuleList(LongFilter(width) for _ in range(2 * seeds))

    def forward(self, x: Tensor) -> Tensor:
        seeds, batch, n, width = x.shape
        parts = self.inputs(x).split(width, -1)
        flat = [part.flatten(0, 1) for part in parts]
        if self.kind == "attention":
            y = rotary_attention(*flat)
        elif self.kind == "shift by one token":
            y = F.pad(flat[0], (0, 0, 1, 0))[:, :-1]
        elif self.kind == "width-4 convolution":
            u = F.pad(parts[1].permute(1, 0, 3, 2).reshape(batch, seeds * width, n), (3, 0))
            u = F.conv1d(u, self.kernel.reshape(seeds * width, 1, 4), groups=seeds * width)
            y = F.gelu(flat[0]) * u.view(batch, seeds, width, n).permute(1, 0, 3, 2).flatten(0, 1)
        elif self.kind == "RG-LRU":  # without the convolution that Griffin puts in front of it: that is a partner of its own here
            keep, write = t.sigmoid(self.gates(parts[1])).split(width, -1)
            log_a = -8 * F.softplus(self.decay) * keep - 1e-4  # never exactly 0, so the square root has a gradient
            y = F.gelu(flat[0]) * self.core(flat[1], log_a.flatten(0, 1), write.flatten(0, 1))[0]
        elif self.kind == "sLSTM":
            z, log_i, forget, out_gate = flat
            y = t.sigmoid(out_gate) * self.core(t.tanh(z), log_i, F.logsigmoid(forget))
        elif self.kind == "mLSTM":
            q, k, v, out_gate = flat
            log_i, log_f = F.logsigmoid(self.gates(x)).flatten(0, 1).unbind(-1)
            y = t.sigmoid(out_gate) * self.core(q, k, v, log_i, log_f)
        else:  # Hyena: every seed has its own two filters
            filters = [make(n) for make in self.filters]
            y = t.cat([self.core(*(part[s] for part in parts), filters[2 * s], filters[2 * s + 1]) for s in range(seeds)])
        return self.out(y.view(seeds, batch, n, width))


class ToyModel(nn.Module):
    """Embedding, then for each layer a mixer and an MLP (both residual), then a readout over the 16 values. Several copies side by side."""

    def __init__(self, layers: Sequence[str], cores: dict[str, Callable], copies: int, seed: int, width: int = TOY_WIDTH):
        super().__init__()
        n = copies
        t.manual_seed(seed)
        self.embed = nn.Parameter(t.randn(n, N_KEYS + N_VALUES + N_FILLER, width))
        self.mixers = nn.ModuleList(ToyMixer(kind, n, cores, width) if kind != "nothing" else None for kind in layers)
        self.up = nn.ModuleList(Linears(n, width, 2 * width) for _ in layers)
        self.down = nn.ModuleList(Linears(n, 2 * width, width) for _ in layers)
        self.head = Linears(n, width, N_VALUES)

    def forward(self, tokens: Tensor) -> Tensor:
        """tokens (seed, batch, n) -> logits (seed, batch, n, 16)"""
        x = t.stack([embed[ids] for embed, ids in zip(self.embed, tokens)])
        for mixer, up, down in zip(self.mixers, self.up, self.down):
            if mixer is not None:
                x = x + mixer(F.layer_norm(x, x.shape[-1:]))
            x = x + down(F.gelu(up(F.layer_norm(x, x.shape[-1:]))))
        return self.head(F.layer_norm(x, x.shape[-1:]))


@t.no_grad()
def toy_accuracy(model: ToyModel, task: str, batch: int = 512, seed: int = 10_000, **task_settings) -> list[float]:
    """Share of right answers on fresh sequences, one number per copy."""
    device = model.embed.device
    tokens, answers = TOY_TASKS[task](batch, t.Generator(device).manual_seed(seed), **task_settings)
    logits = model(tokens.expand(len(model.embed), -1, -1))[:, :, -answers.shape[1] :]
    return (logits.argmax(-1) == answers).float().mean((1, 2)).tolist()


def train_toy(
    layers: Sequence[str], task: str, cores: dict[str, Callable], copies: int = 6, seed: int = 0, steps: int | None = None, batch: int = 64,
    lr: float = 3e-3, device: t.device | str = "cpu",
) -> ToyModel:
    """Train several copies side by side, each with its own start and its own data. `layers` lists the mixers from the bottom up, e.g. ("RG-LRU", "attention")."""
    steps = steps or {"next door": 1200, "under a heading": 2000}[task]
    model = ToyModel(layers, cores, copies, seed).to(device)
    parameters, n = list(model.parameters()), copies
    optimizer = t.optim.AdamW(parameters, lr=lr, weight_decay=0.01)
    schedule = t.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    generator = t.Generator(device).manual_seed(seed)
    for _ in range(steps):
        tokens, answers = TOY_TASKS[task](batch * n, generator)
        tokens, answers = tokens.view(n, batch, -1), answers.view(n, batch, -1)
        logits = model(tokens)[:, :, -answers.shape[-1] :]
        loss = n * F.cross_entropy(logits.flatten(0, 2), answers.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, math.sqrt(n))
        optimizer.step()
        schedule.step()
    return model.eval()


# ---------------------------------------------------------------------------------------------- plots
def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def plot_crossing(results: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]], languages: Sequence[str] = LANGUAGES) -> None:
    """Two big grids: the language each crossed model speaks, and whose code it gives. Rows are running states, columns are lists.

    results[wording of the state's message, wording of the list's message] = one (language, code, both) triple per set of messages.
    Every cell is filled in proportion to its replies; grey is "none of the four".
    """
    n, colors = len(languages), [LANGUAGE_COLORS[name] for name in languages]
    wordings = list(dict.fromkeys(of_state for of_state, _ in results))
    size = n * len(wordings)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.9))
    for ax, part, title in ((axes[0], 0, "Which language does it speak?"), (axes[1], 1, "Whose code does it give?")):
        for (of_state, of_list), scores in results.items():
            answers = np.stack([score[part] for score in scores])
            top, first = n * wordings.index(of_state), n * wordings.index(of_list)
            for i in range(n):
                for j in range(n):
                    left = first + j - 0.48
                    for k, color in [*enumerate(colors), (-1, GREY)]:
                        share = 0.96 * float((answers[:, i, j] == k).mean())
                        ax.barh(top + i, share, left=left, height=0.94, color=color, linewidth=0)
                        left += share
        for border in range(n, size, n):
            ax.axhline(border - 0.5, color=INK, linewidth=2)
            ax.axvline(border - 0.5, color=INK, linewidth=2)
        ax.set(xticks=range(size), yticks=range(size), xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5), aspect="equal")
        ax.set_xticklabels([*languages] * len(wordings), fontsize=9, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticklabels([*languages] * len(wordings), fontsize=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=13, pad=24)
        for k, wording in enumerate(wordings):
            middle = n * k + (n - 1) / 2
            ax.text(middle, -0.62, wording, ha="center", va="bottom", fontsize=9.5)
            ax.text(size - 0.42, middle, wording, ha="left", va="center", rotation=270, fontsize=9.5)
        ax.set_xlabel("attention list from the message in ...", fontsize=10)
        ax.set_ylabel("running state from the message in ...", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in [*colors, GREY]]
    fig.legend(handles, [*(f"{name}, or its message's code" for name in languages), "none of the four"], loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    plt.show()


def plot_partner_table(table: dict[tuple[str, str, str], list[float]], guessing: dict[str, float]) -> None:
    """Accuracy of every partner: on "next door" under and over attention, and on "under a heading" under it. Dots are the separately trained copies."""
    panels = [("next door", "under", "value next to its key,\npartner UNDER attention"), ("next door", "over", "value next to its key,\npartner OVER attention"),
              ("under a heading", "under", "value 5 to 12 tokens below its heading,\npartner UNDER attention")]
    partners = [p for p in PARTNERS if ("next door", p, "under") in table]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 0.42 * len(partners) + 1.5), sharey=True)
    for ax, (task, place, title) in zip(axes, panels):
        for y, partner in enumerate(partners):
            if (task, partner, place) in table:
                scores = table[task, partner, place]
                control = partner in ("nothing", "shift by one token", "width-4 convolution")
                ax.barh(y, np.mean(scores), height=0.62, color=GREY if control else BLUE)
                ax.plot(scores, [y] * len(scores), "o", color=INK, markersize=3.5)
        ax.axvline(guessing[task], color=RED, linestyle="--", linewidth=1.2)
        ax.set(xlim=(0, 1.03), xlabel="share of right answers", yticks=range(len(partners)), yticklabels=partners)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", length=0)
        _clean(ax)
    axes[0].invert_yaxis()
    axes[0].annotate("attention\nwithout help", (guessing["next door"], 0.0), xytext=(guessing["next door"] + 0.08, 0.2), color=RED, fontsize=8, va="center")
    fig.tight_layout()
    plt.show()


def plot_told(shares: dict[str, dict[str, dict[str, float]]]) -> None:
    """shares[form][condition] = {"state's": ..., "list's": ..., "English": ...}: which language the replies are in, for every wording of the message."""
    conditions = list(next(iter(shares.values())))
    parts = (("state's", VIOLET, "the running state's language"), ("list's", YELLOW, "the list's language"), ("English", GREY, "English"))
    fig, axes = plt.subplots(1, len(shares), figsize=(13.2, 0.5 * len(conditions) + 1.7), sharey=True)
    for ax, (form, rows) in zip(axes, shares.items()):
        for y, condition in enumerate(conditions):
            left = 0.0
            for name, color, _ in parts:
                share = rows[condition][name]
                ax.barh(y, share, left=left, height=0.68, color=color, edgecolor="white", linewidth=1.2)
                if share > 0.14:
                    ax.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center", fontsize=9, color="white" if color == VIOLET else INK)
                left += share
        ax.set(xlim=(0, 1), xticks=[], yticks=range(len(conditions)))
        ax.set_yticklabels(conditions, fontsize=10)
        ax.set_title(form, fontsize=10)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("the instruction was read by ...", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color, _ in parts]
    fig.legend(handles, [f"answers in {label}" for *_, label in parts], loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    plt.show()


def plot_entry_sweep(sweeps: dict[str, tuple[list[str], list[float], dict[str, float]]]) -> None:
    """One row per wording. Left: paste ONE entry of the instructed list into the neutral list; how often does the running state's language come back?
    Right: the controls."""
    fig, axes = plt.subplots(len(sweeps), 2, figsize=(14, 2.15 * len(sweeps) + 0.3), squeeze=False, width_ratios=(4, 1.25))
    for (ax, side), (form, (tokens, shares, controls)) in zip(axes, sweeps.items()):
        ax.bar(range(len(tokens)), shares, width=0.72, color=VIOLET)
        ax.plot(range(len(tokens)), [0] * len(tokens), "_", color=INK, markersize=9)
        ax.set(xticks=range(len(tokens)), xlim=(-0.6, len(tokens) - 0.4))
        ax.set_xticklabels(tokens, fontsize=8.5, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(form, fontsize=10, loc="left")
        ax.set_ylabel("answers in the\nstate's language", fontsize=9)
        side.barh(range(len(controls)), list(controls.values()), height=0.6, color=GREY)
        for y, share in enumerate(controls.values()):
            side.text(share + 0.03, y, f"{share:.0%}", va="center", fontsize=9)
        side.set(xlim=(0, 1.2), xticks=[], yticks=range(len(controls)))
        side.set_yticklabels(list(controls), fontsize=8.5)
        side.invert_yaxis()
        side.set_title("controls", fontsize=10, loc="left")
        ax.set(ylim=(0, 1.05), yticks=[0, 0.5, 1], yticklabels=["0%", "50%", "100%"])
        ax.tick_params(axis="x", length=0)
        side.tick_params(length=0)
        _clean(ax)
        side.spines[["top", "right", "bottom"]].set_visible(False)
    axes[-1, 0].set_xlabel("the one entry of the list that comes from a message with an instruction (all the others come from the neutral message)", fontsize=9)
    fig.tight_layout()
    plt.show()


def plot_quiz(panels: dict[str, tuple[list[tuple[str, list[float]]], tuple[float, ...] | None]]) -> None:
    """One panel per quiz question: every run as a dot, the interval edges as dashed lines."""
    fig, axes = plt.subplots(1, len(panels), figsize=(2.75 * len(panels), 3.2))
    for ax, (title, (runs, edges)) in zip(axes, panels.items()):
        for x, (_, values) in enumerate(runs):
            ax.plot([x + 0.07 * (k - (len(values) - 1) / 2) for k in range(len(values))], values, "o", color=VIOLET if x == 0 else INK, markersize=5, alpha=0.85)
        for edge in edges or ():
            ax.axhline(edge, color=GREY, linestyle="--", linewidth=1)
        ax.set(ylim=(-0.04, 1.04), xlim=(-0.6, len(runs) - 0.4), xticks=range(len(runs)))
        ax.set_xticklabels([name for name, _ in runs], fontsize=8)
        ax.set_title(title, fontsize=9)
        _clean(ax)
    fig.tight_layout()
    plt.show()


def plot_hold_times(times: np.ndarray, layers: Sequence[int], tokens_left: int, word: str) -> None:
    """Per recurrent layer: what share of its channels loses half of a write at `word` after 1, 2-3, 4-7, ... tokens, or still holds it at the end."""
    edges = [1, 2, 4, 8]
    edges += [16] if tokens_left > 16 else []
    names = [f"{low}" if high == low + 1 else f"{low} to {high - 1}" for low, high in zip(edges, edges[1:])] + [f"{edges[-1]} to {tokens_left}"]
    shares = [((times >= low) & (times < high)).mean(1) for low, high in zip(edges, [*edges[1:], np.inf])] + [np.isinf(times).mean(1)]
    shades = plt.get_cmap("Blues")(np.linspace(0.12, 0.62, len(names))).tolist() + [VIOLET]
    fig, ax = plt.subplots(figsize=(10.5, 0.27 * len(layers) + 1.7))
    left = np.zeros(len(layers))
    for share, shade, name in zip(shares, shades, [f"{name} token" + "s" * (name != "1") for name in names] + ["still holds it when the answer starts"]):
        ax.barh(range(len(layers)), share, left=left, height=0.8, color=shade, edgecolor="white", linewidth=0.8, label=name)
        left += share
    ax.set(xlim=(0, 1), xlabel=f'share of the layer\'s channels, by how long a write at "{word}" keeps half its size', yticks=range(len(layers)), yticklabels=[f"layer {i}" for i in layers])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=9)
    _clean(ax)
    fig.tight_layout()
    plt.show()
