"""A reader that answers questions about a sentence from one vector. W29 and W30 share it.

The reader is a frozen GPT-2 with one trained matrix. The sentence itself never reaches it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from safetensors.torch import load_file, save_file
from torch import Tensor

from . import gpt2_core as core

READ_AFTER, WRITE_BEFORE = 6, 9  # blocks run before we take a donor, and before we put it back

# Sentences with known facts. With a space before it, every word below is one token in GPT-2,
# SmolLM2 and Qwen2.5, so all three models can read the same sentences.


def words(text: str) -> list[str]:
    return text.split()


PEOPLE = words("""
    Alice John Mary Tom James Anna David Sarah Peter Laura Paul Emma Mark Lisa Kevin Rachel Simon
    Kate Daniel Amy Brian Helen Adam Jane Robert Susan Eric Maria Jack Julia Steve Linda Frank
    Karen Henry Grace Oscar Ruth""")
THINGS = words("""
    drink book phone camera hat ring bag letter knife guitar key box ball coat map watch bottle
    ticket lamp radio computer painting gun sword doll flag rope basket mirror wallet blanket
    helmet hammer pencil pillow umbrella candle cup""")
PLACES = words("""
    office kitchen garden school park hospital car church library hotel restaurant bathroom
    basement forest museum station theater store bar airport prison bedroom tent garage barn
    castle factory temple lab truck cave tower palace studio gym bank court market""")
VERBS = words("left found dropped hid kept saw wanted broke")
WORDS = {"person": PEOPLE, "thing": THINGS, "place": PLACES, "verb": VERBS}

FULL = " {person} {verb} the {thing} in the {place}."
PLACE_FIRST = " In the {place}, {person} {verb} the {thing}."
NO_PLACE = " {person} {verb} the {thing}."
NO_PERSON = " The {thing} was in the {place}."
NO_THING = " {person} was in the {place}."
UNKNOWN = "unknown"

QUESTIONS = {
    "person": " The person's name is",
    "thing": " The thing is called the",
    "place": " It all happened in the",
}
KINDS = tuple(QUESTIONS)
Facts = dict[str, str]


PARTS = {"test": {0}, "choose": {1}, "train": {2, 3, 4, 5, 6, 7}}


def part_of(fact: Facts) -> str:
    """Every combination of person, verb and thing belongs to exactly one part."""
    code = sum(WORDS[kind].index(fact[kind]) for kind in ("person", "verb", "thing")) % 8
    return next(name for name, codes in PARTS.items() if code in codes)


def draw_facts(count: int, seed: int, part: str = "train") -> list[Facts]:
    """Combine a person, a verb, a thing and a place at random, within one part."""
    rng, facts = random.Random(seed), []
    while len(facts) < count:
        fact = {kind: rng.choice(words) for kind, words in WORDS.items()}
        if part_of(fact) == part:
            facts.append(fact)
    return facts


def groups(facts: list[Facts], kind: str) -> list[list[Facts]]:
    """Split sentences so that any two in a group can trade their `kind` word.

    The part depends on the sum of three word numbers. A new word with the same remainder keeps
    the sentence in its part, so no trade can recreate a training sentence.
    """
    found: dict[int, list[Facts]] = {}
    for fact in facts:
        remainder = 0 if kind == "place" else WORDS[kind].index(fact[kind]) % 8
        found.setdefault(remainder, []).append(fact)
    return list(found.values())


def write(template: str, facts: Iterable[Facts], ending: str = "") -> list[str]:
    """Fill in the template. An ending such as " again" goes before the full stop."""
    return [template[:-1].format(**fact) + ending + "." for fact in facts]


def answers(template: str, fact: Facts) -> list[str]:
    """The right answer to each question, or "unknown" when the sentence doesn't say."""
    return [fact[kind] if f"{{{kind}}}" in template else UNKNOWN for kind in KINDS]


# Donors


VECTORS: dict[str, Tensor] = {}  # every sentence is run once, then remembered


@torch.no_grad()
def collect(texts: Sequence[str], size: int = 256) -> Tensor:
    """The state of each text's last token after six blocks, as [text, 768]."""
    tokenizer, _ = core.load()
    lengths: dict[int, list[str]] = {}
    for text in dict.fromkeys(texts):
        if text not in VECTORS:
            lengths.setdefault(len(tokenizer(text).input_ids), []).append(text)
    for group in lengths.values():
        for part in (group[i : i + size] for i in range(0, len(group), size)):
            resid = core.embed(core.encode(part))
            for index in range(READ_AFTER):
                resid, _ = core.run_block(index, resid)
            VECTORS.update(zip(part, resid[:, -1].clone(), strict=True))
    return torch.stack([VECTORS[text] for text in texts])


# The reader


class Prompts:
    """Questions of equal length, run through the first nine blocks once."""

    @torch.no_grad()
    def __init__(self, texts: Sequence[str]) -> None:
        resid = core.embed(core.encode(texts))
        self.earlier = {}
        for index in range(core.LAYERS):
            if index == WRITE_BEFORE:
                self.last = resid[:, -1]
            resid, (key, value) = core.run_block(index, resid)
            if index >= WRITE_BEFORE:
                self.earlier[index] = key[:, :, :-1], value[:, :, :-1]
        self.scores = core.lens(resid[:, -1])


def cross(
    questions: Tensor, donors: Tensor, mean: Tensor, scale: float, matrix: Tensor, bias: Tensor
) -> Tensor:
    """Add every translated donor to every question's last state: `[question, donor, 768]`."""
    translated = (donors - mean) / scale @ matrix + bias
    return questions[:, None] + translated[None]


class Reader:
    """Move a donor into a question and let GPT-2's last three blocks answer it."""

    def __init__(self, donors: Tensor) -> None:
        self.mean = donors.mean(0)
        self.scale = (donors - self.mean).norm(dim=1).mean().item() / 10
        self.matrix = torch.zeros(core.WIDTH, core.WIDTH, requires_grad=True)
        self.bias = torch.zeros(core.WIDTH, requires_grad=True)

    def scores(self, prompts: Prompts, donors: Tensor, words: Tensor | None = None) -> Tensor:
        """One score per word, as `[question, donor, word]`. By default, all of GPT-2's words."""
        _, model = core.load()
        start = cross(prompts.last, donors, self.mean, self.scale, self.matrix, self.bias)
        resid = start.flatten(0, 1)[:, None]
        for index, (key, value) in prompts.earlier.items():
            earlier = (
                key.repeat_interleave(len(donors), dim=0),
                value.repeat_interleave(len(donors), dim=0),
            )
            resid, _ = core.run_block(index, resid, earlier)
        final = model.transformer.ln_f(resid[:, 0])
        table = model.lm_head.weight if words is None else model.lm_head.weight[words]
        return (final @ table.T).unflatten(0, start.shape[:2])

    @torch.no_grad()
    def answer(self, prompts: Prompts, donors: Tensor) -> tuple[list[list[str]], Tensor]:
        """The most likely word for every question and donor, and its probability."""
        tokenizer, _ = core.load()
        confidence, best = self.scores(prompts, donors).softmax(-1).max(-1)
        return [[tokenizer.decode(i).strip() for i in row] for row in best.tolist()], confidence


def training_words(prompts: Prompts, near: int = 40, others: int = 500) -> Tensor:
    """The words that compete during training. Tests always use the whole vocabulary.

    They are every answer, the words closest to each answer, what GPT-2 would say to the bare
    questions, and some random ones.
    """
    _, model = core.load()
    said = [word for kind in KINDS for word in WORDS[kind]]
    right = torch.tensor([core.token(f" {word}") for word in (*said, UNKNOWN)])
    # On the CPU, even with the model on a GPU: this copy of the table is large.
    table = F.normalize(model.lm_head.weight.detach().cpu(), dim=1)
    close = (table[right.cpu()] @ table.T).topk(near, dim=1).indices.flatten()
    said_alone = prompts.scores.topk(20).indices.flatten()
    generator = torch.Generator().manual_seed(0)
    random_words = torch.randperm(len(table), generator=generator, device="cpu")[:others]
    return torch.cat([close, said_alone.cpu(), random_words]).unique().to(said_alone.device)


def train(rows: list[tuple[str, list[str]]], steps: int, seed: int = 0, batch: int = 32) -> Reader:
    """Fit the matrix so that the right word wins. `rows` holds texts and their three answers."""
    donors = collect([text for text, _ in rows])
    reader, prompts = Reader(donors), Prompts(list(QUESTIONS.values()))
    words = training_words(prompts)
    place = {word: i for i, word in enumerate(words.tolist())}
    ids = {word: place[core.token(f" {word}")] for _, said in rows for word in said}
    targets = torch.tensor([[ids[word] for word in said] for _, said in rows]).T
    rates = [8e-3, 0.5]  # the bias is one row, so it can take much larger steps
    optimizer = torch.optim.Adam(
        [{"params": [reader.matrix]}, {"params": [reader.bias]}], lr=rates[0]
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=rates, total_steps=steps, pct_start=0.1, cycle_momentum=False
    )
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        picks = torch.randint(len(rows), (batch,), generator=generator, device="cpu")
        scores = reader.scores(prompts, donors[picks], words)
        loss = F.cross_entropy(scores.flatten(0, 1), targets[:, picks].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return reader


# Trained readers are kept in this folder. Training one takes about two minutes.

SAVED = Path(__file__).parent / "results" / "readers"
RETRAIN = SAVE = False  # set by --retrain and --save


def file_of(name: str, rows: list[tuple[str, list[str]]], steps: int, seed: int) -> Path:
    """The name changes with everything that training depends on, so no file can be out of date."""
    settings = [core.MODEL, core.REVISION, READ_AFTER, WRITE_BEFORE, WORDS, QUESTIONS]
    text = json.dumps([*settings, rows, steps, seed])
    return SAVED / f"{name}-seed-{seed}-{sha256(text.encode()).hexdigest()[:10]}.safetensors"


def ready(name: str, rows: list[tuple[str, list[str]]], steps: int, seed: int = 0) -> Reader:
    """The reader that `train` returns for these rows. It is loaded if we have it.

    Its matrix is kept in 16 bits. A new reader is rounded in the same way.
    """
    path = file_of(name, rows, steps, seed)
    if path.is_file() and not RETRAIN:
        parts = load_file(path)
        reader = Reader(parts["mean"][None])
        reader.mean, reader.scale = parts["mean"], parts["scale"].item()
        reader.matrix, reader.bias = parts["matrix"].float(), parts["bias"]
        return reader
    reader = train(rows, steps, seed)
    small = reader.matrix.detach().half()
    reader.matrix, reader.bias = small.float(), reader.bias.detach()
    if SAVE:
        path.parent.mkdir(exist_ok=True)
        scale = torch.tensor(reader.scale, dtype=torch.double)
        parts = {"matrix": small, "bias": reader.bias, "mean": reader.mean, "scale": scale}
        save_file({key: part.contiguous() for key, part in parts.items()}, path)
    return reader


def command(
    week: str,
    experiment: Callable[[], dict],
    summary: Callable[[dict], str],
    draw: Callable[[dict], Figure],
    more: Callable[[dict], str] | None = None,
) -> None:
    """The command of `gpt2_core`, with --retrain. Together with --save it replaces the readers.

    What answers a later question of the guide is only printed with --more.
    """
    global RETRAIN, SAVE
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--more", action="store_true")
    asked, rest = parser.parse_known_args()
    RETRAIN, SAVE = asked.retrain, "--save" in rest
    sys.argv[1:] = rest
    core.command(week, experiment, more if asked.more and more else summary, draw)


# A linear probe, to ask whether the vector holds an answer that the reader misses


def one_column_per_word(said: Sequence[str]) -> tuple[list[str], Tensor]:
    names = sorted(set(said))
    return names, F.one_hot(torch.tensor([names.index(word) for word in said])).float()


def fit_ridge(donors: Tensor, target: Tensor, ridge: float) -> Callable[[Tensor], Tensor]:
    """Ridge regression from a vector to the columns of `target`."""
    mean, centered = donors.mean(0), donors - donors.mean(0)
    gram = centered @ centered.T
    penalty = ridge * gram.diagonal().mean() * torch.eye(len(gram))
    weights = centered.T @ torch.linalg.solve(gram + penalty, target - target.mean(0))
    return lambda states: (states - mean) @ weights + target.mean(0)


def fit_probe(
    donors: Tensor, said: Sequence[str], ridge: float = 0.3
) -> Callable[[Tensor], list[str]]:
    """A linear probe from a vector to one of the words in `said`."""
    names, target = one_column_per_word(said)
    score = fit_ridge(donors, target, ridge)
    return lambda states: [names[index] for index in score(states).argmax(1).tolist()]


RIDGES = 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001
FOLDS = 5


def choose_ridge(donors: Tensor, said: Sequence[str]) -> float:
    """The ridge with the smallest squared error on sentences that the probe didn't learn from.

    Every sentence is left out once. The test sentences play no part in this.
    """
    _, target = one_column_per_word(said)
    fold = torch.arange(len(donors)) % FOLDS
    errors = {
        ridge: sum(
            (fit_ridge(donors[fold != out], target[fold != out], ridge)(donors[fold == out]))
            .sub(target[fold == out])
            .square()
            .sum()
            .item()
            for out in range(FOLDS)
        )
        for ridge in RIDGES
    }
    return min(errors, key=errors.__getitem__)
