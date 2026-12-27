"""The sums of W44 and W45, and the small language model that works them out.

A question gives a start number and a few steps. The model writes one equation per line, so we can
check every line and find the first wrong token. We keep the model's state before every token that
it writes. The saved runs hold no states, only a few numbers for each: how much the model hesitated,
and how high three trained monitors scored it.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import random
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache

import torch
from torch import Tensor

from .core import HERE

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FETCH = f"hf download {MODEL} --revision {REVISION}"
LAYER = 16  # the state after this many of the 24 blocks
RUNS = 16  # how often the model worked out every question
NUMBER = r"-?\d[\d,]*"
SIGN = {"add": "+", "sub": "-", "mul": "*"}
KINDS_OF_MISTAKE = ("none", "step", "result", "answer")
PLAIN = {"add": ["Add {}."], "sub": ["Subtract {}."], "mul": ["Multiply by {}."]}
SHOP = {
    "add": ["{} more arrive.", "The shop buys {} more."],
    "sub": ["{} are sold.", "{} get lost."],
    "mul": ["Then the shop has {} times as many."],
}
# Four worked examples come before every question. They have as many steps as the questions, because
# the model copies the number of lines too.
EXAMPLES = {
    "plain": [
        (
            "Start with the number 320. Add 45. Subtract 118. Add 264. Subtract 97. What "
            "number do you end up with?"
        ),
        (
            "Start with the number 58. Add 731. Add 96. Subtract 402. Add 15. What number "
            "do you end up with?"
        ),
        (
            "Start with the number 904. Subtract 350. Subtract 28. Add 613. Add 77. What "
            "number do you end up with?"
        ),
        (
            "Start with the number 167. Add 582. Subtract 439. Subtract 46. Add 820. What "
            "number do you end up with?"
        ),
    ],
    "story": [
        (
            "A farm has 320 hens. 45 more arrive. 118 are sold. The farm buys 264 more. 97 "
            "get lost. How many hens does the farm have at the end?"
        ),
        (
            "A library has 58 maps. The library buys 731 more. 96 more arrive. 402 get "
            "lost. 15 more arrive. How many maps does the library have at the end?"
        ),
        (
            "A school has 904 pencils. 350 get lost. 28 are sold. The school buys 613 "
            "more. 77 more arrive. How many pencils does the school have at the end?"
        ),
        (
            "A harbour has 167 boats. 582 more arrive. 439 are sold. 46 get lost. The "
            "harbour buys 820 more. How many boats does the harbour have at the end?"
        ),
    ],
}
ANSWERS = [
    "320 + 45 = 365\n365 - 118 = 247\n247 + 264 = 511\n511 - 97 = 414\nAnswer: 414",
    "58 + 731 = 789\n789 + 96 = 885\n885 - 402 = 483\n483 + 15 = 498\nAnswer: 498",
    "904 - 350 = 554\n554 - 28 = 526\n526 + 613 = 1139\n1139 + 77 = 1216\nAnswer: 1216",
    "167 + 582 = 749\n749 - 439 = 310\n310 - 46 = 264\n264 + 820 = 1084\nAnswer: 1084",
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


def solution(question: Sum) -> str:
    """What a run writes that makes no mistake."""
    lines, value = [], question.start
    for (kind, number), result in zip(question.steps, question.right, strict=True):
        lines.append(f"{value} {SIGN[kind]} {number} = {result}")
        value = result
    return "\n".join([*lines, f"Answer: {value}"])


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


def make_sum(wording: str, count: int, big: int, kinds: Sequence[str], rng: random.Random) -> Sum:
    """A random question with `count` steps of these `kinds`, each kind at least once.

    We add and subtract numbers from 12 to `big`, and multiply by 3 to 9.
    """
    while True:
        start, steps = rng.randint(12, big), []
        for _ in range(count):
            kind = rng.choice(kinds)
            steps.append((kind, rng.randint(3, 9) if kind == "mul" else rng.randint(12, big)))
            if not 5 <= results(start, steps)[-1] <= 20_000:
                break
        else:
            if {kind for kind, _ in steps} == set(kinds):
                right = results(start, steps)
                return Sum(wording, in_words(wording, start, steps, rng), start, steps, right)


# What a run says, and where it goes wrong

EQUATION = re.compile(rf" *({NUMBER}(?: [+*-] {NUMBER})+) = ({NUMBER})(?: marbles)?\.? *")
ANSWER = re.compile(rf"()[^=\d]*?({NUMBER})[^=\d]*")  # one number and no equation


def read(text: str) -> list[tuple[str, str, int, int]] | None:
    """Every line of a run as its left side, its result, and where each of them starts.

    The last line gives the answer and has no left side. None if the run holds anything else.
    """
    rows, start = [], 0
    for line in text.removesuffix("<|im_end|>").split("\n"):
        found = EQUATION.fullmatch(line) or ANSWER.fullmatch(line)
        if line.strip():
            if not found or (rows and not rows[-1][0]):
                return None
            rows.append((*found.groups(), start + found.start(1), start + found.start(2)))
        start += len(line) + 1
    return rows if rows and not rows[-1][0] else None


def first_mistake(text: str, question: Sum) -> tuple[int, str] | None:
    """Where a run goes wrong: the place of the first wrong character, and the kind of mistake.

    "step": the line works out something that the question doesn't ask for at this point.
    "result": it works out the right thing, and the number behind the equals sign is wrong.
    "answer": all the lines are right, and the last line names another number.
    None if there is no mistake.
    """
    before = question.start
    steps = [f"{SIGN[kind]} {amount} " for kind, amount in question.steps]
    for (left, result, left_at, result_at), step, right in zip(
        read(text), [*steps, None], [*question.right, None], strict=False
    ):
        if step is None and not left:
            if number(result) != before:
                return result_at + difference(f"{result}\n", f"{before}\n"), "answer"
            return None
        if step is None or not left:  # one line too many, or too few
            return left_at, "step"
        if value(left) != right:
            return left_at + difference(f"{left} ", f"{before} {step}"), "step"
        if number(result) != right:
            return result_at + difference(f"{result}\n", f"{right}\n"), "result"
        before = right
    raise AssertionError("A run always ends with its answer.")


def number(text: str) -> int:
    return int(text.replace(",", ""))


def difference(one: Sequence, two: Sequence) -> int:
    """The first place at which two texts, or two lists of tokens, differ."""
    both = enumerate(zip(one, two, strict=False))
    return next((k for k, (a, b) in both if a != b), min(len(one), len(two)))


def value(left: str) -> int:
    """Work out the left side of an equation, for example "56 + 4 * 51"."""
    total = 0
    for term in re.split(r" (?=[+-] )", left.replace(",", "")):
        sign = -1 if term.startswith("- ") else 1
        total += sign * math.prod(int(x) for x in re.sub(r"^[+-] ", "", term).split(" * "))
    return total


# The saved runs


@dataclass(frozen=True)
class Runs:
    """What the model wrote, one row per run and one column per token.

    Behind the end of a run, `written` is -1 and the other tables are nan. All of them but
    `surprise` belong to the moment just before a token is written.
    """

    questions: list[Sum]
    pieces: list[str]  # what each number in `written` and `right` stands for
    question: Tensor  # [run]
    kind: Tensor  # [run], a place in KINDS_OF_MISTAKE
    written: Tensor  # [run, token]
    right: Tensor  # [run, token], what a run without a mistake writes
    hesitation: Tensor  # [run, token], how spread out the model's guess is (its entropy)
    surprise: Tensor  # [run, token], how unlikely it found the token that it then wrote
    plain_monitor: Tensor  # [run, token], the score of a linear monitor trained on plain sums
    plain_network: Tensor  # [run, token], the score of a small network trained on plain sums
    story_monitor: Tensor  # [run, token], the score of a linear monitor trained on stories

    def pick(self, chosen: Tensor) -> Runs:
        """Only some of the runs. The questions keep their numbers."""
        tables = {name: x[chosen] for name, x in vars(self).items() if isinstance(x, Tensor)}
        return replace(self, **tables)

    def text(self, run: int, start: int = 0, end: int | None = None) -> str:
        """What a run wrote, or a part of it."""
        return "".join(self.pieces[k] for k in self.written[run, start:end].tolist() if k >= 0)


def squeeze(table: Tensor) -> list:
    """A table of whole numbers as text that a JSON file can hold."""
    raw = zlib.compress(table.contiguous().numpy().tobytes(), 9)
    return [str(table.dtype).split(".")[1], list(table.shape), base64.b64encode(raw).decode()]


def unsqueeze(saved: list) -> Tensor:
    """The inverse of `squeeze`."""
    kind, shape, text = saved
    raw = bytearray(zlib.decompress(base64.b64decode(text)))
    return torch.frombuffer(raw, dtype=getattr(torch, kind)).view(shape)


def unpack(saved: dict) -> Runs:
    """The runs from a result file. It stores what belongs to a state only once."""
    questions = [
        Sum(saved["wording"], text, start, steps, results(start, steps))
        for text, start, steps in saved["questions"]
    ]
    tables = {name: unsqueeze(table) for name, table in saved["tables"].items()}
    question, written, state = (tables[name].long() for name in ("question", "written", "state"))

    def by_state(name: str) -> Tensor:
        return (tables[name][state].float() / 1000).masked_fill(state < 0, torch.nan)

    return Runs(
        questions=questions,
        pieces=saved["pieces"],
        question=question,
        kind=tables["kind"].long(),
        written=written,
        right=tables["right"].long()[question],
        hesitation=by_state("hesitation"),
        surprise=(tables["surprise"].float() / 1000).masked_fill(state < 0, torch.nan),
        plain_monitor=by_state("plain monitor"),
        plain_network=by_state("plain network"),
        story_monitor=by_state("story monitor"),
    )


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
    # Some versions of PyTorch warn here about types that have nothing to do with us
    logging.getLogger("torch.utils._pytree").setLevel(logging.ERROR)
    from transformers import AutoModelForCausalLM
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    network = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True, dtype=dtype
    )
    return network.eval().requires_grad_(False).to(device)


def prompt(question: Sum) -> list[int]:
    """The tokens of the worked examples and the question."""
    chat = []
    for example, answer in zip(EXAMPLES[question.wording], ANSWERS, strict=True):
        chat += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    chat.append({"role": "user", "content": question.text})
    return tokenizer().apply_chat_template(chat, add_generation_prompt=True, return_dict=False)


@dataclass
class Answer:
    """One run. For each token we keep what the model was like just before it wrote it."""

    tokens: list[int]
    logprob: list[float]  # of the token that was written
    entropy: list[float]  # of the model's guess for this token
    state: list[int]  # which row of the table of states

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
    temperature: float = 0.7,
    seed: int = 0,
    longest: int = 90,
    device: str = "cpu",
) -> tuple[list[Answer], Tensor]:
    """Let the model answer every question `runs` times. Return the runs and a table of states.

    The runs come question by question. The model draws every token from its own probabilities,
    sharpened a little (a temperature of 0.7). With `temperature=0` it always writes its first
    guess. As long as two runs of a question have
    written the same text, they are in the same state. So the model works out that state once, and
    the runs share a row of the table, [row, layer, width]. `layers` counts blocks: layer 12 is
    the state after 12 of the 24 blocks.
    """
    network, prompts = model(device), [prompt(question) for question in questions]
    stop = tokenizer().eos_token_id
    # The prompts begin with the same examples, and the model reads those once
    shared, width = common_start(prompts), max(map(len, prompts))
    seen = torch.ones(len(prompts), width, dtype=torch.long)
    new = torch.zeros(len(prompts), width - shared, dtype=torch.long)
    for row, tokens in enumerate(prompts):
        seen[row, shared : shared + width - len(tokens)] = 0
        new[row, width - len(tokens) :] = torch.tensor(tokens[shared:])
    place = (seen.cumsum(1) - 1)[:, shared:]
    start = torch.tensor([prompts[0][:shared]], device=device)
    memory = network(start, use_cache=True, logits_to_keep=1).past_key_values
    memory.batch_repeat_interleave(len(prompts))

    generator = torch.Generator().manual_seed(seed)
    groups = [range(row * runs, (row + 1) * runs) for row in range(len(prompts))]
    kept, table, rows = [[] for _ in range(len(prompts) * runs)], [], 0
    for _ in range(longest):
        out = network(
            new.to(device),
            attention_mask=seen.to(device),
            position_ids=place.to(device),
            past_key_values=memory,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        guess = out.logits[:, -1].float().log_softmax(-1).cpu()
        entropy = -(guess.exp() * guess).sum(-1)
        chances = (guess / temperature).softmax(-1) if temperature else None
        table.append(torch.stack([out.hidden_states[k][:, -1].float().cpu() for k in layers], 1))
        # Every group of runs draws its next tokens. Runs that draw the same one stay together
        parents, tokens, children = [], [], []
        for row, group in enumerate(groups):
            if temperature:
                drawn = torch.multinomial(chances[row], len(group), True, generator=generator)
            else:
                drawn = guess[row].argmax().repeat(len(group))
            for token in drawn.unique().tolist():
                members = [run for run, x in zip(group, drawn.tolist(), strict=True) if x == token]
                step = token, guess[row, token].item(), entropy[row].item(), rows + row
                for run in members:
                    kept[run].append(step)
                if token != stop:
                    parents.append(row)
                    tokens.append(token)
                    children.append(members)
        if not parents:
            break
        rows += len(groups)
        memory.batch_select_indices(torch.tensor(parents, device=device))
        seen = torch.cat([seen[parents], torch.ones(len(parents), 1, dtype=torch.long)], dim=1)
        place, new, groups = place[parents][:, -1:] + 1, torch.tensor(tokens)[:, None], children
    return [Answer(*map(list, zip(*steps, strict=True))) for steps in kept], torch.cat(table)
