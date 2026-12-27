"""The sums of W44 and W45, and the small language model that works them out.

A question gives a start number and a few steps. The model writes one equation per line, so we can
check every line. For every result it writes, we keep two of its states: the one just before the
first digit, and the one just after the last. The saved runs hold these states reduced to a few
numbers, so that you can study them without the model.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from .core import HERE

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LAYER = 16  # the state after this many of the 24 blocks
NUMBER = r"-?\d[\d,]*"
SIGN = {"add": "+", "sub": "-", "mul": "*"}
PLAIN = {"add": ["Add {}."], "sub": ["Subtract {}."], "mul": ["Multiply by {}."]}
SHOP = {
    "add": ["{} more arrive.", "The shop buys {} more."],
    "sub": ["{} are sold.", "{} get lost."],
    "mul": ["Then the shop has {} times as many."],
}
# Two worked examples come before every question. They show the model how to write.
EXAMPLES = {
    "plain": [
        (
            "Start with the number 12. Add 5. Multiply by 3. Subtract 8. "
            "What number do you end up with?"
        ),
        (
            "Start with the number 30. Subtract 4. Multiply by 2. Multiply by 5. Add 11. "
            "What number do you end up with?"
        ),
    ],
    "story": [
        (
            "A farm has 12 hens. 5 more arrive. Then the farm has 3 times as many. 8 are sold. "
            "How many hens does the farm have at the end?"
        ),
        (
            "A library has 30 maps. 4 get lost. Then the library has 2 times as many. "
            "Then the library has 5 times as many. The library buys 11 more. "
            "How many maps does the library have at the end?"
        ),
    ],
}
ANSWERS = [
    "12 + 5 = 17\n17 * 3 = 51\n51 - 8 = 43\nAnswer: 43",
    "30 - 4 = 26\n26 * 2 = 52\n52 * 5 = 260\n260 + 11 = 271\nAnswer: 271",
]


# The questions


@dataclass(frozen=True)
class Sum:
    """A question, its steps, and the right number at the end of every line."""

    wording: str  # "plain" or "story"
    text: str
    start: int
    steps: list[tuple[str, int]]
    right: list[int]


def results(start: int, steps: Sequence[tuple[str, int]]) -> list[int]:
    """The right number after every step."""
    numbers, value = [], start
    for kind, number in steps:
        value = {"add": value + number, "sub": value - number, "mul": value * number}[kind]
        numbers.append(value)
    return numbers


def in_words(wording: str, start: int, steps: Sequence[tuple[str, int]], rng: random.Random) -> str:
    if wording == "plain":
        first, last, say = (
            f"Start with the number {start}.",
            "What number do you end up with?",
            PLAIN,
        )
    else:
        first, say = f"A toy shop has {start} marbles.", SHOP
        last = "How many marbles does the shop have at the end?"
    return " ".join([first, *(rng.choice(say[kind]).format(n) for kind, n in steps), last])


def make_sum(wording: str, count: int, big: int, rng: random.Random) -> Sum:
    """A random question with `count` steps, at least one of them a multiplication.

    We add and subtract numbers from 12 to `big`, and multiply by 3 to 9.
    """
    while True:
        start, steps = rng.randint(12, 99), []
        for _ in range(count):
            kind = rng.choice(["add", "sub", "mul"])
            steps.append((kind, rng.randint(3, 9) if kind == "mul" else rng.randint(12, big)))
            if not 5 <= results(start, steps)[-1] <= 20_000:
                break
        else:
            if any(kind == "mul" for kind, _ in steps):
                right = results(start, steps)
                return Sum(wording, in_words(wording, start, steps, rng), start, steps, right)


# The saved runs


@dataclass(frozen=True)
class Runs:
    """What the model wrote, one row per run and one column per line.

    `states` is [run, line, 2, width]: the model's state just before the first digit of the line's
    result, and its state just after the last digit.
    """

    questions: list[Sum]
    question: Tensor  # which question each run answers
    text: list[str]
    written: Tensor  # the result at the end of each line
    right: Tensor  # what that result should be
    surprise: Tensor  # minus the log-probability that the model gave to the result it wrote
    states: Tensor

    def pick(self, chosen: Tensor) -> Runs:
        """Only some of the runs. The questions keep their numbers."""
        rows = (self.written, self.right, self.surprise, self.states)
        text = [text for text, keep in zip(self.text, chosen.tolist(), strict=True) if keep]
        return Runs(self.questions, self.question[chosen], text, *(row[chosen] for row in rows))


def equations(text: str, count: int) -> list[tuple[str, int]] | None:
    """The first lines of a run, for example ("56 * 9", 504). None if one isn't an equation."""
    lines = text.split("\n")[:count]
    found = [re.fullmatch(rf"({NUMBER}(?: [+*-] {NUMBER})+) = ({NUMBER})", line) for line in lines]
    if len(found) < count or None in found:
        return None
    return [(match[1], int(match[2].replace(",", ""))) for match in found]


def value(left: str) -> int:
    """Work out the left side of an equation, for example "56 + 4 * 51"."""
    total = 0
    for term in re.split(r" (?=[+-] )", left.replace(",", "")):
        sign = -1 if term.startswith("- ") else 1
        total += sign * math.prod(int(x) for x in re.sub(r"^[+-] ", "", term).split(" * "))
    return total


def pack(runs: Runs) -> dict:
    """Store every different state once, with one byte per number."""
    table, row = runs.states.flatten(0, 2).unique(dim=0, return_inverse=True)
    scale = table.abs().amax(0) / 127
    small = (table / scale).round().to(torch.int8)
    return {
        "questions": [[q.wording, q.text, q.start, q.steps] for q in runs.questions],
        "question": runs.question.tolist(),
        "text": runs.text,
        "surprise": [[round(x, 3) for x in row] for row in runs.surprise.tolist()],
        "scale": [float(f"{x:.4g}") for x in scale.tolist()],
        "table": base64.b64encode(small.numpy().tobytes()).decode(),
        "row": base64.b64encode(row.to(torch.int32).numpy().tobytes()).decode(),
    }


def unpack(saved: dict) -> Runs:
    """The inverse of `pack`, up to rounding."""
    questions = [
        Sum(wording, text, start, [tuple(step) for step in steps], results(start, steps))
        for wording, text, start, steps in saved["questions"]
    ]
    question, scale = torch.tensor(saved["question"]), torch.tensor(saved["scale"])
    count = len(questions[0].steps)
    written = torch.tensor([[x for _, x in equations(text, count)] for text in saved["text"]])
    table = torch.frombuffer(bytearray(base64.b64decode(saved["table"])), dtype=torch.int8)
    row = torch.frombuffer(bytearray(base64.b64decode(saved["row"])), dtype=torch.int32)
    states = (table.view(-1, len(scale)).float() * scale)[row.long()].view(*written.shape, 2, -1)
    right = torch.tensor([q.right for q in questions])[question]
    surprise = torch.tensor(saved["surprise"])
    return Runs(questions, question, saved["text"], written, right, surprise, states)


@cache
def saved_runs(wording: str) -> Runs:
    """The committed runs: "plain" for W44, "story" for W45."""
    return unpack(json.loads((HERE / "results" / f"sums_{wording}.json").read_text("utf-8")))


# The model


@cache
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


@cache
def model(device: str = "cpu"):
    """The pinned model from the local cache, without touching the network."""
    from transformers import AutoModelForCausalLM

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    network = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=dtype
    )
    return network.eval().requires_grad_(False).to(device)


def prompt(question: Sum) -> list[int]:
    """The tokens of the two worked examples and the question."""
    chat = []
    for example, answer in zip(EXAMPLES[question.wording], ANSWERS, strict=True):
        chat += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    chat.append({"role": "user", "content": question.text})
    return tokenizer().apply_chat_template(chat, add_generation_prompt=True, return_dict=False)


@dataclass
class Answer:
    """One run: its tokens and, for each token, what the model was like just before writing it."""

    tokens: list[int]
    logprob: Tensor  # [token] of the token that was written
    entropy: Tensor  # [token] of the model's guess for this token
    states: Tensor  # [token, layer, width]

    @property
    def text(self) -> str:
        return tokenizer().decode(self.tokens)


def common_start(rows: Sequence[Sequence[int]]) -> int:
    """How many tokens all rows share at the beginning. Every row keeps at least one of its own."""
    most = min(map(len, rows)) - 1
    return next((k for k in range(most) if len({row[k] for row in rows}) > 1), most)


@torch.inference_mode()
def work_out(
    questions: Sequence[Sum],
    runs: int = 8,
    *,
    layers: Sequence[int] = (LAYER,),
    temperature: float = 1.0,
    seed: int = 0,
    longest: int = 120,
    device: str = "cpu",
) -> list[Answer]:
    """Let the model answer every question `runs` times, and stop after the last line we need.

    The answers come question by question. The model draws every token from its own probabilities.
    With `temperature=0` it always writes its first guess. `layers` counts blocks: layer 12 is the
    state after 12 of the 24 blocks.
    """
    network, prompts = model(device), [prompt(question) for question in questions]
    # The prompts begin with the same two examples, so the model reads those only once
    shared = common_start(prompts)
    start = torch.tensor([prompts[0][:shared]], device=device)
    memory = network(start, use_cache=True, logits_to_keep=1).past_key_values
    rows, width = len(prompts) * runs, max(map(len, prompts)) - shared
    memory.batch_repeat_interleave(rows)
    new = torch.zeros(rows, width, dtype=torch.long)
    seen = torch.ones(rows, shared + width, dtype=torch.long)
    for row in range(rows):
        rest = prompts[row // runs][shared:]
        new[row, width - len(rest) :] = torch.tensor(rest)
        seen[row, shared : shared + width - len(rest)] = 0
    new, seen = new.to(device), seen.to(device)
    place = (seen.cumsum(1) - 1)[:, shared:]
    generator = torch.Generator(device).manual_seed(seed)
    (newline,), stop = tokenizer().encode("\n"), tokenizer().eos_token_id
    needed = torch.tensor([len(q.steps) for q in questions], device=device)
    needed, lines = (
        needed.repeat_interleave(runs),
        torch.zeros(rows, dtype=torch.long, device=device),
    )
    over, kept = torch.zeros(rows, dtype=torch.bool, device=device), []
    for _ in range(longest):
        out = network(
            new,
            attention_mask=seen,
            position_ids=place,
            past_key_values=memory,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        guess = out.logits[:, -1].float().log_softmax(-1)
        if temperature:
            token = torch.multinomial((guess / temperature).softmax(-1), 1, generator=generator)
        else:
            token = guess.argmax(-1, keepdim=True)
        states = torch.stack([out.hidden_states[k][:, -1] for k in layers], dim=1)
        entropy = -(guess.exp() * guess).sum(-1)
        kept.append((token[:, 0], guess.gather(1, token)[:, 0], entropy, states.float(), ~over))
        lines += token[:, 0] == newline
        over = over | (lines >= needed) | (token[:, 0] == stop)
        if over.all():
            break
        new, place = token, place[:, -1:] + 1
        seen = torch.cat([seen, torch.ones_like(token)], dim=1)
    written, *rest, counts = (torch.stack(x, dim=1).cpu() for x in zip(*kept, strict=True))
    return [
        Answer(written[row, counts[row]].tolist(), *(x[row, counts[row]] for x in rest))
        for row in range(rows)
    ]


def result_places(answer: Answer, count: int) -> list[tuple[int, int]]:
    """Which tokens hold the first and the last digit of the results on the first lines."""
    ends = [len(tokenizer().decode(answer.tokens[: k + 1])) for k in range(len(answer.tokens))]
    places = []
    for match in list(re.finditer(rf"(?m)= ({NUMBER})$", answer.text))[:count]:
        first = next(k for k, end in enumerate(ends) if end > match.start(1))
        last = next(k for k, end in enumerate(ends) if end >= match.end(1))
        places.append((first, last))
    return places
