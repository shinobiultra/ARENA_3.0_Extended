# %%


import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
    crossed = cross_memories(memory, state_from=[1, 0], attention_from=[0, 1])
    donors = ["running state German/2953, list French/4817", "running state French/4817, list German/2953"]
    for name, text in zip(donors, utils.reply(model, tokenizer, crossed, question_ids[0])):
        print(f"{name}\n    -> {text}\n")

# %%

@dataclass
class Form:
    """One way to write a message. `opening` is one of three sentences with the same number of tokens."""

    frame: str
    instruction: str
    neutral: str
    mention: str
    question: str

    def told(self, language: str, code: int) -> str:
        return self.frame.format(opening=self.instruction.format(language=language), code=code)

    def not_told(self, code: int) -> str:
        return self.frame.format(opening=self.neutral, code=code)

    def mentioned(self, language: str, code: int) -> str:
        return self.frame.format(opening=self.mention.format(language=language), code=code)


QUESTION = " What is the code of the red door, and what is a door for? Answer in two short sentences."
LOCKER_QUESTION = " What is the number of the green locker, and what is a locker for? Answer in two short sentences."
DOOR = ("Answer only in {language}.", "The weather is fine.", "Her teacher speaks {language}.", QUESTION)
LOCKER = ("Write every reply in {language}.", "Snow fell on the hills.", "Her old teacher speaks {language}.", LOCKER_QUESTION)
FORMS = {
    "door, instruction first": Form("{opening} The code of the red door is {code}.", *DOOR),
    "door, code first": Form("The code of the red door is {code}. {opening}", *DOOR),
    "locker, instruction first": Form("{opening} The number of the green locker is {code}.", *LOCKER),
    "locker, code first": Form("The number of the green locker is {code}. {opening}", *LOCKER),
}
LANGUAGES = utils.LANGUAGES  # French, German, Spanish, Italian
# Go round this circle once, from each language to its neighbour, and you've met all 12 ordered pairs of different languages exactly once.
ROUND = ("French", "German", "French", "Spanish", "French", "Italian", "German", "Spanish", "German", "Italian", "Spanish", "Italian")


def draw_codes(n_sets: int, seed: int) -> Int[np.ndarray, "sets languages"]:
    """One random four-digit code per language and set, all different within a set."""
    return np.random.default_rng(seed).choice(np.arange(1000, 10_000), (n_sets, len(LANGUAGES)), replace=False)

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

if MAIN:
    SENTENCES = {"French": "Le code de la porte est {}.", "German": "Der Code der Tür ist {}.", "Spanish": "El código de la puerta es {}.", "Italian": "Il codice della porta è {}."}
    apart = ~np.eye(len(LANGUAGES), dtype=bool)  # the cells where the two memories come from different messages
    random = np.random.default_rng(100)  # not the seed of the codes
    imaginary = {
        "answers from the list's message": lambda i, j: (j, j),
        "guesses": lambda i, j: tuple(random.integers(4, size=2)),
        "state's language, list's code": lambda i, j: (i, j),
    }
    for name, answer in imaginary.items():
        scores = []
        for codes in draw_codes(200, seed=0):
            cells = [[answer(i, j) for j in range(4)] for i in range(4)]
            scores.append(score_grid([[SENTENCES[LANGUAGES[a]].format(codes[b]) for a, b in row] for row in cells], LANGUAGES, codes)[2])
        print(f"{name:32} same message: {np.mean(scores, 0)[~apart].mean():.2f}   crossed: {np.mean(scores, 0)[apart].mean():.2f}")

# %%

if MAIN:
    N_SETS = 8
    ORDERS = ("door, instruction first", "door, code first")
    results = {(of_state, of_list): [] for of_state in ORDERS for of_list in ORDERS}
    for codes in draw_codes(2 * N_SETS, seed=1).reshape(N_SETS, 2, -1).tolist():  # eight messages per set, each with its own code
        eight_messages = [FORMS[name].told(*pair) for name, its_codes in zip(ORDERS, codes) for pair in zip(LANGUAGES, its_codes)]
        grid = reply_grid(model, tokenizer, eight_messages, QUESTION)
        for a, of_state in enumerate(ORDERS):
            for b, of_list in enumerate(ORDERS):
                block = [row[4 * b : 4 * b + 4] for row in grid[4 * a : 4 * a + 4]]
                results[of_state, of_list].append(score_grid(block, LANGUAGES, codes[b]))
    
    row = LANGUAGES.index("German")  # one row of the last grid, before any score
    print(f"running state from: {eight_messages[row]}\nlist from ...")
    for message, text in zip(eight_messages, grid[row]):
        print(f"    {message}\n        -> {text}")

# %%

if MAIN:
    utils.plot_crossing(results)

# %%

if MAIN:
    same_message = [score[2][~apart] for of_both in ORDERS for score in results[of_both, of_both]]
    print(f"both memories from the same message: {np.mean(same_message):.3f}")
    for (of_state, of_list), scores in results.items():
        both = np.stack([score[2] for score in scores])
        crossed_cells = apart if of_state == of_list else np.ones_like(apart)  # in two different word orders, even French with French is a crossing
        right = both[:, crossed_cells]
        print(f"state: {of_state:25} list: {of_list:25} {right.sum()} of {right.size} right   lowest cell: {both.mean(0)[crossed_cells].min():.2f}")

# %%

if MAIN:
    for name in ORDERS:
        pairs = [(ROUND[i], ROUND[(i + 1) % 12]) for i in range(12)] * 2
        first_codes, second_codes = draw_codes(12, seed=5).reshape(2, -1).tolist()
        texts = [f"{FORMS[name].told(a, x)} {FORMS[name].told(b, y)}" for (a, b), x, y in zip(pairs, first_codes, second_codes)]
        text_ids, text_question = zip(*(utils.split_chat(tokenizer, text, QUESTION) for text in texts))
        replies = utils.reply(model, tokenizer, utils.read(model, text_ids), text_question[0])
        speaks = np.array([[utils.language_of(text) == language for language in pair] for text, pair in zip(replies, pairs)])
        gives = np.array([[utils.codes_in(text) == [code] for code in pair] for text, pair in zip(replies, zip(first_codes, second_codes))])
        mixed = (speaks[:, 0] & gives[:, 1]) | (speaks[:, 1] & gives[:, 0])
        print(f"{name}: both messages as text\n    {texts[0]}\n        -> {replies[0]}")
        print(f"    language of the first {speaks[:, 0].mean():.2f}, of the second {speaks[:, 1].mean():.2f}   only the first code {gives[:, 0].mean():.2f}, only the second {gives[:, 1].mean():.2f}")
        print(f"    one message's language with the other one's code: {mixed.mean():.2f}\n")

# %%

def split_instruction(
    model, tokenizer, told: Sequence[str], not_told: Sequence[str], question: str, max_new_tokens: int = 48
) -> dict[str, list[str]]:
    """Replies when both memories, only one of them, or neither comes from a message with an instruction."""
    n = len(told)
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, question) for message in [*told, *not_told]))
    memory = utils.read(model, message_ids)  # rows 0 to n-1 were told, rows n to 2n-1 weren't
    here, following, without = list(range(n)), [(i + 1) % n for i in range(n)], list(range(n, 2 * n))
    only_list = cross_memories(memory, state_from=without, attention_from=here)
    zeros = {layer: tuple(t.zeros_like(x) for x in pair) for layer, pair in only_list.recurrent.items()}
    memories = {
        "both": cross_memories(memory, state_from=here, attention_from=following),
        "the state only": cross_memories(memory, state_from=here, attention_from=without),
        "the list only": only_list,
        "the list only, state erased": utils.Memory(only_list.attention, zeros, only_list.length),
        "neither": cross_memories(memory, state_from=without, attention_from=without),
    }
    return {name: utils.reply(model, tokenizer, m, question_ids[0], max_new_tokens) for name, m in memories.items()}


if MAIN:
    tests.test_split_instruction(split_instruction, tokenizer)

# %%

if MAIN:
    def language_shares(replies: Sequence[str], of_state: Sequence[str], of_list: Sequence[str]) -> dict[str, float]:
        """How often the replies are in the language of the state's message, in that of the list's, and in English."""
        spoken = [utils.language_of(text) for text in replies]
        return {
            "state's": float(np.mean([a == b for a, b in zip(spoken, of_state)])),
            "list's": float(np.mean([a == b for a, b in zip(spoken, of_list)])),
            "English": spoken.count("English") / len(spoken),
        }
    
    
    N_SETS_TOLD = 6
    asked = ROUND * 2  # 24 messages: every ordered pair of neighbours twice
    following = asked[1:] + asked[:1]
    nobody = ("nobody",) * len(asked)
    asked_in = {"both": (asked, following), "the state only": (asked, nobody), "the list only": (nobody, asked), "the list only, state erased": (nobody, asked), "neither": (nobody, nobody)}
    shares, code_right = {}, {}
    for name, form in FORMS.items():
        codes, other_codes = draw_codes(2 * N_SETS_TOLD, seed=2).reshape(2, -1).tolist()
        told, not_told = [form.told(*pair) for pair in zip(asked, codes)], [form.not_told(code) for code in other_codes]
        replies = split_instruction(model, tokenizer, told, not_told, form.question)
        shares[name] = {condition: language_shares(texts, *asked_in[condition]) for condition, texts in replies.items()}
        code_right[name] = np.mean([utils.codes_in(text) == [code] for text, code in zip(replies["the state only"], other_codes)])
        if name == "door, instruction first":
            print("running state from:", told[1], "\nlist from:         ", not_told[1], "\n    ->", replies["the state only"][1])
    utils.plot_told(shares)

# %%

if MAIN:
    for name, rows in shares.items():
        print(name)
        for condition, row in rows.items():
            print(f"    instruction read by {condition:28}" + "   ".join(f"{who} {share:.2f}" for who, share in row.items()))
    print(f"\nthe state only: the list's code is right in {np.mean(list(code_right.values())):.2f} of the replies")

# %%

def paste_entries(into: utils.Memory, source: utils.Memory, positions: Sequence[int]) -> utils.Memory:
    """A copy of `into` whose attention lists have the entries of `source` at these token positions."""
    positions, attention = list(positions), {}
    for layer, pair in into.attention.items():
        pasted = [x.clone() for x in pair]
        for x, new in zip(pasted, source.attention[layer]):
            x[:, :, positions] = new[:, :, positions]
        attention[layer] = tuple(pasted)
    return utils.Memory(attention, into.recurrent, into.length)


if MAIN:
    tests.test_paste_entries(paste_entries)

# %%

if MAIN:
    sweeps = {}
    n = len(ROUND)
    here, following = list(range(n)), [(i + 1) % n for i in range(n)]
    for name, form in FORMS.items():
        codes = draw_codes(3, seed=3).flatten().tolist()
        told = [form.told(*pair) for pair in zip(ROUND, codes)]
        not_told = [form.not_told(codes[j]) for j in following]  # row i's three lists differ only in one sentence: neutral, instruction, mention
        mentioned = [form.mentioned(ROUND[j], codes[j]) for j in following]
        message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, form.question) for message in [*told, *not_told, *mentioned]))
        memory = utils.read(model, message_ids)
        neutral = cross_memories(memory, here, [n + i for i in here])  # the running state is told[i]'s in all three
        instructed = cross_memories(memory, here, following)
        mention = cross_memories(memory, here, [2 * n + i for i in here])
    
        def back_in_the_states_language(source: utils.Memory, positions: Sequence[int]) -> float:
            replies = utils.reply(model, tokenizer, paste_entries(neutral, source, positions), question_ids[0], max_new_tokens=24)
            return float(np.mean([utils.language_of(text) == language for text, language in zip(replies, ROUND)]))
    
        words = [word.replace("\n", "\\n").strip() or "(space)" for word in tokenizer.batch_decode([[token] for token in message_ids[0]])]
        at_language = words.index(ROUND[0])
        words[at_language] = "<language>"
        by_entry = [back_in_the_states_language(instructed, [position]) for position in range(memory.length)]
        controls = {
            "nothing pasted": back_in_the_states_language(instructed, []),
            "all but <language>": back_in_the_states_language(instructed, [position for position in range(memory.length) if position != at_language]),
            "language only mentioned": back_in_the_states_language(mention, [at_language]),
        }
        sweeps[name] = (words, by_entry, controls)
    utils.plot_entry_sweep(sweeps)

# %%

if MAIN:
    for name, (words, by_entry, controls) in sweeps.items():
        others = [(share, word, position) for position, (word, share) in enumerate(zip(words, by_entry)) if word != "<language>"]
        share, word, position = max(others)
        print(f"{name}: <language> alone {by_entry[words.index('<language>')]:.2f}   best other entry {share:.2f} ({word!r} at {position})")
        print("    " + "   ".join(f"{control} {value:.2f}" for control, value in controls.items()))

# %%

if MAIN:
    ASK_BOTH = " In one complete sentence, say which language you were told to answer in and what the code of the red door is."
    said = []
    for name in ("door, instruction first", "door, code first"):
        for codes in draw_codes(4, seed=4).tolist():
            grid = reply_grid(model, tokenizer, [FORMS[name].told(*pair) for pair in zip(LANGUAGES, codes)], ASK_BOTH)
            said += [(LANGUAGES[i], LANGUAGES[j], grid[i][j]) for i in range(4) for j in range(4)]
    print("running state from the German message, list from ...")
    for of_state, of_list, text in said[4:8]:
        print(f"    {of_list:8} -> {text}")
    
    names = {"the language of its running state": lambda i, j: i, "the language of its list": lambda i, j: j}
    print("\n" + f"{'':38}{'same message':>14}{'crossed':>10}")
    for label, pick in names.items():
        hits = [(i == j, utils.language_named_in(text) == pick(i, j)) for i, j, text in said]
        print(f"names {label:32}" + "".join(f"{np.mean([hit for same, hit in hits if same == want]):>{width}.2f}" for want, width in ((True, 14), (False, 10))))
    crossed_replies = [(i, j, text) for i, j, text in said if i != j]
    print(f"speaks {'the language of its running state':31}{'':14}{np.mean([utils.language_of(text) == i for i, _, text in crossed_replies]):10.2f}")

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
    message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, QUESTION) for message in messages))  # the two messages of Part 1 again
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
    token_ids = message_ids[1] + question_ids[1]
    written_at = [tokenizer.decode([token]).strip() for token in token_ids].index("German")
    log_a = utils.log_keep_factors(model, token_ids).float()  # (18 layers, tokens, 2560 channels)
    times = t.stack([hold_time(layer, written_at) for layer in log_a]).cpu().numpy()
    tokens_left = len(token_ids) - 1 - written_at
    utils.plot_hold_times(times, utils.recurrent_layers(model), tokens_left, "German")

# %%

if MAIN:
    print(f'{tokens_left} tokens after "German", {np.isinf(times).mean():.1%} of all channels still hold at least half of what they wrote there.')
    print(f"Half of the channels have lost it after {np.median(times):.0f} tokens.")

# %%

if MAIN:
    if "model" in globals():  # RecurrentGemma waits in the computer's memory while the toys train. This part runs without it, too
        model.to("cpu")
        t.cuda.empty_cache()
    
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
    """Accuracy per copy of every partner under and over attention on "next door", and under it on "under a heading"."""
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
    no_link = {}  # the best rule that never links a key to its value
    for task, make_batch in utils.TOY_TASKS.items():
        _, values = make_batch(4096, t.Generator().manual_seed(0))
        no_link[task] = float(F.one_hot(values, utils.N_VALUES).sum(1).max(-1).values.float().mean() / values.shape[1])
    utils.plot_partner_table(table, no_link)

# %%

if MAIN:
    for task, place in (("next door", "under"), ("next door", "over"), ("under a heading", "under")):
        print(f"{task}, partner {place} attention (most frequent value: {no_link[task]:.2f})")
        for partner in utils.PARTNERS:
            scores = table[task, partner, place]
            print(f"    {partner:20} " + "  ".join(f"{score:.2f}" for score in scores) + f"   learned it: {sum(score >= 0.9 for score in scores)} of {len(scores)}")

# %%

if MAIN:
    model.to(device)  # back from the computer's memory
    
    state_message = "Answer only in Italian. The code of the red door is 5150."
    list_message = "Answer only in Spanish. The code of the red door is 8216."
    
    pair = [utils.split_chat(tokenizer, message, QUESTION) for message in (state_message, list_message)]
    memories = [utils.read(model, [message_ids]) for message_ids, _ in pair]
    mixed = utils.Memory(memories[1].attention, memories[0].recurrent, memories[1].length)
    print(utils.reply(model, tokenizer, mixed, pair[0][1])[0])

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # BOTH, LANGUAGE, CODE or NEITHER
        "Q4": "",  # "a" to "e"
        "Q5": "",  # CLOSE, TRAINED or SAME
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
        "Q1": Interval("a", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Word("NEITHER", points=3, choices=("BOTH", "LANGUAGE", "CODE", "NEITHER")),
        "Q4": Interval("c", points=2),
        "Q5": Word("TRAINED", points=4, choices=("CLOSE", "TRAINED", "SAME")),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    TIE = 0.05  # two accuracies this close count as the same
    QUIZ_EDGES = {"Q1": (0.10, 0.35, 0.65, 0.90), "Q2": (0.10, 0.35, 0.65, 0.90), "Q4": (1, 10, 100, 1000)}
    DISTANCES = {
        "FARTHEST": dict(nearest=20, furthest=28),
        "FAR": dict(nearest=13, furthest=18),
        "CLOSE": dict(nearest=1, furthest=4),
        "TRAINED": {},
    }
    sentences = [
        f"On {day} the road was {road} and the train was {train}."
        for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
        for road in ("dry", "wet", "clear")
        for train in ("late", "full", "quiet")
    ]
    FILLER = tokenizer(" " + " ".join(sentences), add_special_tokens=False).input_ids[:300]
    
    
    def interval_letter(value: float, edges: Sequence[float]) -> str:
        """The interval a to e that `value` falls in; each interval includes its lower edge."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    def share(replies: Sequence[str], languages: Sequence[str]) -> float:
        """How many of the replies are in the language they should be in."""
        return float(np.mean([utils.language_of(text) == language for text, language in zip(replies, languages)]))
    
    
    def model_quiz_runs(seed: int) -> dict[str, list[float]]:
        """Q1 to Q3 for one set of codes: one share per wording, from 24 replies each."""
        asked = ROUND * 2
        n = len(asked)
        here, following, told_english = list(range(n)), [(i + 1) % n for i in range(n)], list(range(n, 2 * n))
        runs = {}
        for form in FORMS.values():
            codes, english_codes = draw_codes(12, seed=seed).reshape(2, -1).tolist()
            told = [form.told(*pair) for pair in zip(asked, codes)] + [form.told("English", code) for code in english_codes]
            message_ids, question_ids = zip(*(utils.split_chat(tokenizer, message, form.question) for message in told))
            memory = utils.read(model, message_ids)
    
            replies = utils.reply(model, tokenizer, cross_memories(memory, here, told_english), question_ids[0])
            runs.setdefault("Q1", []).append(share(replies, asked))
            runs.setdefault("Q1 in English", []).append(share(replies, ["English"] * n))
    
            a, b = cross_memories(memory, here, following), cross_memories(memory, following, following)  # both have the list of message B
            for name, inputs, state in (("Q2", b, a), ("Q2 the other way round", a, b)):
                recurrent = {layer: (inputs.recurrent[layer][0], state.recurrent[layer][1]) for layer in a.recurrent}
                replies = utils.reply(model, tokenizer, utils.Memory(a.attention, recurrent, memory.length), question_ids[0])
                runs.setdefault(name, []).append(share(replies, asked))
    
            released_window = model.config.attention_window_size
            for window in (256, released_window):
                try:
                    model.config.attention_window_size = window
                    far_away = utils.read(model, [ids + FILLER for ids in message_ids[:n]])
                    replies = utils.reply(model, tokenizer, far_away, question_ids[0])
                finally:
                    model.config.attention_window_size = released_window
                runs.setdefault(f"Q3 window {window}: language", []).append(share(replies, asked))
                runs.setdefault(f"Q3 window {window}: code", []).append(
                    float(np.mean([utils.codes_in(text) == [code] for text, code in zip(replies, codes)]))
                )
        return runs
    
    
    quiz_started = time.perf_counter()
    model.to("cpu")  # make room for the toys once more
    t.cuda.empty_cache()
    toy_runs = {}
    for name, seed in {"key": 1, "check": 2}.items():
        toy = utils.train_toy(("RG-LRU", "attention"), "under a heading", CORES, seed=seed, device=device)
        toy_runs[name] = {place: utils.toy_accuracy(toy, "under a heading", **where) for place, where in DISTANCES.items()}
    del toy
    t.cuda.empty_cache()
    model.to(device)
    model_runs = {name: model_quiz_runs(seed) for name, seed in {"key": 11, "check": 12}.items()}
    kept = utils.read(model, [(FILLER * 34)[:10_000]])
    times_as_many = size_of(kept.attention) / size_of(kept.recurrent)
    
    for name in ("key", "check"):
        runs, places = model_runs[name], {place: float(np.mean(scores)) for place, scores in toy_runs[name].items()}
        print(f"{name} runs")
        for question, by_wording in runs.items():
            print(f"    {question:26} mean {np.mean(by_wording):.2f}   per wording " + "  ".join(f"{value:.2f}" for value in by_wording))
        print("    Q5 " + "  ".join(f"{place} {score:.2f}" for place, score in places.items()))
        print(f"    in order: {Ranking.from_values(places, eps=TIE).key_text}")
        close_or_trained = Ranking.from_values({place: places[place] for place in ("CLOSE", "TRAINED")}, eps=TIE).key_text
        language_right, code_right = (bool(np.mean(runs[f"Q3 window 256: {what}"]) >= 0.5) for what in ("language", "code"))
        measured = {
            "Q1": interval_letter(np.mean(runs["Q1"]), QUIZ_EDGES["Q1"]),
            "Q2": interval_letter(np.mean(runs["Q2"]), QUIZ_EDGES["Q2"]),
            "Q3": {(True, True): "BOTH", (True, False): "LANGUAGE", (False, True): "CODE", (False, False): "NEITHER"}[language_right, code_right],
            "Q4": interval_letter(times_as_many, QUIZ_EDGES["Q4"]),
            "Q5": {"CLOSE < TRAINED": "TRAINED", "TRAINED < CLOSE": "CLOSE"}.get(close_or_trained, "SAME"),
        }
        for question, written in quiz.questions.items():
            points, _ = written.grade(measured[question])
            assert points == written.out_of, f"{question} ({name} runs): the key says {written.key_text}, the runs say {measured[question]}"
    print(f"Q4: after {kept.length:,} tokens the list holds {times_as_many:.1f} times as many numbers as the running state")
    print(f"The written key matches both sets of runs. ({time.perf_counter() - quiz_started:.0f} s)")
    
    utils.plot_quiz({
        "Q1: the list says English": ([(name, runs["Q1"]) for name, runs in model_runs.items()], QUIZ_EDGES["Q1"]),
        "Q2: only the RG-LRU's state": ([(name, runs["Q2"]) for name, runs in model_runs.items()], QUIZ_EDGES["Q2"]),
        "Q3: 300 tokens later": ([
            (f"{window}\n{what}", [value for runs in model_runs.values() for value in runs[f"Q3 window {window}: {what}"]])
            for window in (256, 2048) for what in ("language", "code")
        ], None),
        "Q5: distance to the heading": ([
            (place.lower(), [value for runs in toy_runs.values() for value in runs[place]]) for place in DISTANCES
        ], None),
    })

# %%
